"use client";

import { useState, useEffect, useCallback } from "react";
import {
  Search,
  Loader2,
  Activity,
  ShieldAlert,
  BarChart3,
  Globe,
  DatabaseZap,
  Clock,
  RefreshCw,
  Lock,
  LogOut,
  ShieldCheck,
} from "lucide-react";
import { Tooltip, ResponsiveContainer, Cell, PieChart, Pie } from "recharts";

type Article = {
  doc_id: string;
  url: string;
  title: string;
  domain: string;
  summary: string;
  stance: string;
  confidence: number;
  cluster_id: string;
  published_at?: string;
  timestamp: string;
};

type SystemStats = {
  ml_profile: string;
  stance_mode: string;
  auth_required?: boolean;
  rss_mb: number;
  article_count: number;
  cluster_count: number;
  lancedb_count: number;
  clustering?: {
    indexed_docs: number;
    cluster_count: number;
    num_bands: number;
    rows_per_band: number;
  };
};

type AuthState = {
  auth_required: boolean;
  password_login_enabled: boolean;
  authenticated: boolean;
  username: string | null;
};

function safeExternalUrl(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.toString();
    }
  } catch {
    // Fall through to safe anchor
  }
  return "#";
}

function formatUtcTimestamp(ts: string, nowMs: number): string {
  if (!ts) return "—";
  const normalized = ts.endsWith("Z") ? ts : `${ts.replace(" ", "T")}Z`;
  const date = new Date(normalized);
  if (Number.isNaN(date.getTime())) return ts;

  const diffMin = Math.floor((nowMs - date.getTime()) / 60000);
  let rel = "";
  if (diffMin >= 0 && diffMin < 60) {
    rel = `${Math.max(1, diffMin)}m ago · `;
  } else if (diffMin >= 60 && diffMin < 1440) {
    rel = `${Math.floor(diffMin / 60)}h ago · `;
  } else if (diffMin >= 1440 && diffMin < 10080) {
    rel = `${Math.floor(diffMin / 1440)}d ago · `;
  }
  return `${rel}${date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  })}`;
}

async function parseJsonSafe(res: Response): Promise<Record<string, unknown>> {
  const text = await res.text();
  try {
    return JSON.parse(text) as Record<string, unknown>;
  } catch {
    return { detail: text || `HTTP ${res.status}` };
  }
}

export default function Dashboard() {
  const [query, setQuery] = useState("");
  const [isSearching, setIsSearching] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [feed, setFeed] = useState<Article[]>([]);
  const [stats, setStats] = useState<SystemStats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState<number>(0);

  const [auth, setAuth] = useState<AuthState | null>(null);
  const [loginUser, setLoginUser] = useState("admin");
  const [loginPass, setLoginPass] = useState("");
  const [isLoggingIn, setIsLoggingIn] = useState(false);

  const loadDashboardData = useCallback(async () => {
    const authRes = await fetch("/api/auth/status", { cache: "no-store" });
    if (authRes.ok) {
      const authData = (await authRes.json()) as AuthState;
      setAuth(authData);
      if (authData.auth_required && !authData.authenticated) {
        return;
      }
    }

    const [feedRes, statsRes] = await Promise.all([
      fetch("/api/feed", { cache: "no-store" }),
      fetch("/api/stats", { cache: "no-store" }),
    ]);

    if (feedRes.status === 401 || statsRes.status === 401) {
      setAuth((prev) =>
        prev ? { ...prev, auth_required: true, authenticated: false } : null
      );
      return;
    }

    if (feedRes.ok) {
      const feedData = (await feedRes.json()) as { articles?: Article[] };
      if (Array.isArray(feedData.articles)) {
        setFeed(feedData.articles);
      }
    }

    if (statsRes.ok) {
      const statsData = (await statsRes.json()) as SystemStats;
      setStats(statsData);
    }
    setNowMs(Date.now());
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const authRes = await fetch("/api/auth/status", { cache: "no-store" });
        if (!active) return;
        if (authRes.ok) {
          const authData = (await authRes.json()) as AuthState;
          if (!active) return;
          setAuth(authData);
          if (authData.auth_required && !authData.authenticated) {
            return;
          }
        }

        const [feedRes, statsRes] = await Promise.all([
          fetch("/api/feed", { cache: "no-store" }),
          fetch("/api/stats", { cache: "no-store" }),
        ]);
        if (!active) return;
        if (feedRes.ok) {
          const feedData = (await feedRes.json()) as { articles?: Article[] };
          if (active && Array.isArray(feedData.articles)) {
            setFeed(feedData.articles);
          }
        }
        if (statsRes.ok) {
          const statsData = (await statsRes.json()) as SystemStats;
          if (active) setStats(statsData);
        }
        if (active) setNowMs(Date.now());
      } catch {
        if (active) setError("Backend engine is currently unreachable.");
      }
    })();

    return () => {
      active = false;
    };
  }, []);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsLoggingIn(true);
    setError(null);
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: loginUser.trim(), password: loginPass }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) {
        setError(String(data.detail || "Authentication failed."));
        return;
      }
      setLoginPass("");
      await loadDashboardData();
    } catch {
      setError("Network error while authenticating.");
    } finally {
      setIsLoggingIn(false);
    }
  };

  const handleLogout = async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    setFeed([]);
    setStats(null);
    await loadDashboardData();
  };

  const handleManualRefresh = async () => {
    setIsRefreshing(true);
    setError(null);
    try {
      await loadDashboardData();
    } catch {
      setError("Failed to refresh dashboard data.");
    } finally {
      setIsRefreshing(false);
    }
  };

  const handleSearch = async (e: React.FormEvent, action: "new" | "update" = "new") => {
    e.preventDefault();
    if (!query.trim()) return;

    setIsSearching(true);
    setError(null);
    try {
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: query.trim(), action, max_results: 15 }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok || data.status !== "success") {
        setError(String(data.detail || `Search failed (HTTP ${res.status}).`));
      }
      await loadDashboardData();
    } catch {
      setError("Network error connecting to ML Engine.");
    } finally {
      setIsSearching(false);
    }
  };

  const handleOfflineSearch = async () => {
    if (!query.trim()) return;

    setIsSearching(true);
    setError(null);
    try {
      const res = await fetch("/api/search_offline", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: query.trim(), action: "new", max_results: 20 }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok || data.status !== "success") {
        setError(String(data.detail || `Offline Search failed (HTTP ${res.status}).`));
      }
      await loadDashboardData();
    } catch {
      setError("Network error connecting to ML Engine.");
    } finally {
      setIsSearching(false);
    }
  };

  const handleClearDB = async () => {
    setError(null);
    try {
      const res = await fetch("/api/clear", { method: "POST" });
      if (!res.ok) {
        const data = await parseJsonSafe(res);
        setError(String(data.detail || "Failed to clear database."));
        return;
      }
      setFeed([]);
      await loadDashboardData();
    } catch {
      setError("Failed to clear database.");
    }
  };

  const handleClearLanceDB = async () => {
    setError(null);
    try {
      const res = await fetch("/api/lancedb/clear", { method: "POST" });
      if (!res.ok) {
        const data = await parseJsonSafe(res);
        setError(String(data.detail || "Failed to clear LanceDB."));
        return;
      }
      await loadDashboardData();
    } catch {
      setError("Failed to clear LanceDB.");
    }
  };

  if (auth && auth.auth_required && !auth.authenticated) {
    return (
      <div className="min-h-screen bg-[#0a0a0c] text-white flex items-center justify-center p-6">
        <div className="w-full max-w-md bg-gray-900/70 border border-gray-800 rounded-2xl p-6 shadow-xl">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2.5 bg-blue-500/10 rounded-xl border border-blue-500/20">
              <Lock className="text-blue-400 w-5 h-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-gray-100">Global Narrative Tracker</h1>
              <p className="text-xs text-gray-400">Authentication required to access OSINT workspace</p>
            </div>
          </div>

          {error && (
            <div className="mb-4 p-3 bg-red-500/10 border border-red-500/20 text-red-400 rounded-lg text-xs flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {auth.password_login_enabled ? (
            <form onSubmit={handleLogin} className="flex flex-col gap-3">
              <input
                type="text"
                placeholder="Username"
                value={loginUser}
                onChange={(e) => setLoginUser(e.target.value)}
                className="bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
                autoComplete="username"
                required
              />
              <input
                type="password"
                placeholder="Password"
                value={loginPass}
                onChange={(e) => setLoginPass(e.target.value)}
                className="bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
                autoComplete="current-password"
                required
              />
              <button
                type="submit"
                disabled={isLoggingIn}
                className="bg-blue-600 hover:bg-blue-500 text-white py-2 rounded-lg text-sm font-medium transition-colors disabled:opacity-50"
              >
                {isLoggingIn ? "Signing in..." : "Sign In"}
              </button>
            </form>
          ) : (
            <p className="text-xs text-gray-400 leading-relaxed">
              This instance is protected by an API key (`API_KEY`) without interactive password login.
              Configure `BACKEND_API_KEY` on the frontend proxy or `AUTH_PASSWORD_HASH` on the backend.
            </p>
          )}
        </div>
      </div>
    );
  }

  const stanceCounts = feed.reduce((acc, curr) => {
    acc[curr.stance] = (acc[curr.stance] || 0) + 1;
    return acc;
  }, {} as Record<string, number>);

  const chartData = [
    { name: "Positive", value: stanceCounts["positive"] || 0, color: "#10b981" },
    { name: "Negative", value: stanceCounts["negative"] || 0, color: "#ef4444" },
    { name: "Neutral", value: stanceCounts["neutral"] || 0, color: "#6b7280" },
  ].filter((d) => d.value > 0);

  const groupedFeed = feed.reduce((acc, curr) => {
    const cluster = curr.cluster_id || "unclustered";
    if (!acc[cluster]) acc[cluster] = [];
    acc[cluster].push(curr);
    return acc;
  }, {} as Record<string, Article[]>);

  return (
    <div className="min-h-screen bg-[#0a0a0c] text-white font-sans p-6">
      {/* HEADER & SEARCH */}
      <header className="max-w-7xl mx-auto flex flex-col lg:flex-row justify-between items-center mb-8 gap-4 border-b border-gray-800 pb-6">
        <div className="flex items-center gap-3">
          <div className="p-3 bg-blue-500/10 rounded-xl border border-blue-500/20">
            <Activity className="text-blue-400 w-6 h-6" />
          </div>
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-gray-100">
              Global Narrative Tracker
            </h1>
            <p className="text-sm text-gray-400">
              Lightweight ONNX Stance Detection &amp; Semantic Clustering
            </p>
          </div>
        </div>

        <form onSubmit={(e) => handleSearch(e, "new")} className="relative w-full lg:w-auto flex flex-wrap gap-2 items-center">
          <div className="relative flex-1 min-w-64">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-500" />
            <input
              type="text"
              placeholder="Enter a topic (e.g. US Economy)..."
              className="w-full bg-gray-900/50 border border-gray-800 rounded-lg pl-10 pr-4 py-2 text-sm focus:outline-none focus:border-blue-500 transition-colors"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <button
            type="submit"
            disabled={isSearching}
            className="bg-blue-600 hover:bg-blue-500 text-white px-4 py-2 rounded-lg text-sm font-medium transition-colors disabled:opacity-50 flex items-center gap-2 whitespace-nowrap"
            title="Live OSINT Search (Replaces Live Feed)"
          >
            {isSearching ? <Loader2 className="w-4 h-4 animate-spin" /> : "Live Search"}
          </button>
          <button
            type="button"
            onClick={(e) => handleSearch(e, "update")}
            disabled={isSearching}
            className="bg-indigo-600 hover:bg-indigo-500 text-white px-3 py-2 rounded-lg text-sm font-medium transition-colors disabled:opacity-50 flex items-center gap-2 whitespace-nowrap"
            title="Append Results to Existing Clusters"
          >
            Append
          </button>
          <button
            type="button"
            onClick={handleOfflineSearch}
            disabled={isSearching}
            className="bg-emerald-600 hover:bg-emerald-500 text-white px-4 py-2 rounded-lg text-sm font-medium transition-colors disabled:opacity-50 flex items-center gap-2 whitespace-nowrap"
            title="Search Historical Offline Vector Memory"
          >
            {isSearching ? <Loader2 className="w-4 h-4 animate-spin" /> : "Offline Search"}
          </button>
          {auth?.auth_required && auth.password_login_enabled && (
            <button
              type="button"
              onClick={handleLogout}
              className="bg-gray-800 hover:bg-gray-700 text-gray-200 px-3 py-2 rounded-lg text-sm font-medium transition-colors flex items-center gap-1.5"
              title="Sign Out"
            >
              <LogOut className="w-4 h-4" />
            </button>
          )}
        </form>
      </header>

      <main className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* LEFT COLUMN: LIVE FEED */}
        <div className="lg:col-span-2 flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold flex items-center gap-2">
              <Globe className="w-5 h-5 text-gray-400" />
              Live Narrative Feed
            </h2>
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={handleManualRefresh}
                disabled={isRefreshing}
                className="text-xs text-gray-300 hover:text-white bg-gray-800/70 hover:bg-gray-800 px-2.5 py-1 rounded-md border border-gray-700 flex items-center gap-1.5 transition-colors disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${isRefreshing ? "animate-spin" : ""}`} />
                Refresh
              </button>
              <div
                className={`flex items-center gap-1.5 text-xs font-medium px-2 py-1 rounded-full ${
                  auth?.auth_required
                    ? "text-blue-300 bg-blue-500/10"
                    : "text-amber-300 bg-amber-500/10"
                }`}
              >
                <ShieldCheck className="w-3.5 h-3.5" />
                {auth?.auth_required ? "Auth Active" : "Local Open"}
              </div>
              <div className="flex items-center gap-2 text-xs font-medium text-emerald-400 bg-emerald-400/10 px-2 py-1 rounded-full">
                <span className="relative flex h-2 w-2">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                </span>
                {stats ? `${stats.ml_profile} / ${stats.stance_mode}` : "Connecting..."}
              </div>
            </div>
          </div>

          <div className="flex-1 bg-gray-900/40 border border-gray-800 rounded-xl p-4 overflow-y-auto h-[700px] flex flex-col gap-4">
            {error && (
              <div className="p-4 bg-red-500/10 border border-red-500/20 text-red-400 rounded-lg flex items-center gap-2">
                <ShieldAlert className="w-5 h-5 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            {feed.length === 0 && !isSearching && (
              <div className="h-full flex flex-col items-center justify-center text-gray-500 gap-2">
                <DatabaseZap className="w-12 h-12 opacity-20" />
                <p>No narratives tracked yet. Search for a topic to begin.</p>
              </div>
            )}

            {Object.entries(groupedFeed).map(([clusterId, clusterArticles]) => (
              <div key={clusterId} className="mb-8 last:mb-0">
                <div className="flex items-center gap-3 mb-4">
                  <div className="bg-purple-500/20 text-purple-400 px-3 py-1 rounded-md text-xs font-bold border border-purple-500/30 tracking-wider">
                    NARRATIVE CLUSTER: {clusterId.toUpperCase()}
                  </div>
                  <div className="h-px flex-1 bg-gradient-to-r from-purple-500/20 to-transparent"></div>
                  <span className="text-xs text-gray-500 font-medium bg-black/40 px-2 py-1 rounded-full border border-white/5">
                    {clusterArticles.length} related articles
                  </span>
                </div>

                <div className="flex flex-col gap-4">
                  {clusterArticles.map((article) => (
                    <a
                      key={article.doc_id}
                      href={safeExternalUrl(article.url)}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="block group"
                    >
                      <div className="bg-gray-900 border border-gray-800 hover:border-gray-700 rounded-lg p-5 transition-all hover:bg-gray-800/50 relative overflow-hidden">
                        <div className="absolute left-0 top-0 bottom-0 w-1 bg-gray-800 group-hover:bg-purple-500/50 transition-colors"></div>
                        <div className="flex items-start justify-between gap-4 mb-3 pl-2">
                          <h3 className="text-md font-medium text-gray-200 group-hover:text-blue-400 transition-colors leading-snug">
                            {article.title}
                          </h3>
                          <span
                            className={`px-2.5 py-1 rounded-md text-xs font-bold whitespace-nowrap ${
                              article.stance === "positive"
                                ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                                : article.stance === "negative"
                                ? "bg-red-500/10 text-red-400 border border-red-500/20"
                                : "bg-gray-500/10 text-gray-400 border border-gray-500/20"
                            }`}
                          >
                            {article.stance.toUpperCase()} ({(article.confidence * 100).toFixed(0)}%)
                          </span>
                        </div>
                        <p className="text-sm text-gray-400 leading-relaxed mb-4 line-clamp-3 pl-2">
                          {article.summary}
                        </p>
                        <div className="flex items-center gap-4 text-xs text-gray-500 font-medium pl-2">
                          <span className="flex items-center gap-1.5 bg-black/40 px-2 py-1 rounded-md border border-white/5">
                            <Globe className="w-3.5 h-3.5" />
                            {article.domain}
                          </span>
                          <span className="flex items-center gap-1.5">
                            <Clock className="w-3.5 h-3.5" />
                            {formatUtcTimestamp(article.published_at || article.timestamp, nowMs)}
                          </span>
                        </div>
                      </div>
                    </a>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* RIGHT COLUMN: ANALYTICS */}
        <div className="flex flex-col gap-6">
          <div className="bg-gray-900/40 border border-gray-800 rounded-xl p-5">
            <h2 className="text-sm font-semibold flex items-center gap-2 text-gray-300 mb-6 uppercase tracking-wider">
              <BarChart3 className="w-4 h-4 text-purple-400" />
              Stance Distribution
            </h2>
            <div className="h-64 w-full">
              {chartData.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={chartData}
                      cx="50%"
                      cy="50%"
                      innerRadius={60}
                      outerRadius={80}
                      paddingAngle={5}
                      dataKey="value"
                    >
                      {chartData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#111",
                        borderColor: "#333",
                        borderRadius: "8px",
                      }}
                      itemStyle={{ color: "#fff" }}
                    />
                  </PieChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-full flex items-center justify-center text-gray-600 text-sm">
                  No data to visualize
                </div>
              )}
            </div>

            <div className="flex justify-center gap-4 mt-2">
              {chartData.map((d) => (
                <div key={d.name} className="flex items-center gap-2 text-xs text-gray-400">
                  <div
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: d.color }}
                  ></div>
                  {d.name} ({d.value})
                </div>
              ))}
            </div>
          </div>

          <div className="bg-gradient-to-br from-blue-900/20 to-purple-900/20 border border-blue-900/30 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-blue-300 mb-2">
              ONNX &amp; Clustering Engine
            </h3>
            <p className="text-xs text-gray-400 leading-relaxed mb-4">
              Vectorized cosine + SimHash clustering with quantized ONNX Runtime inference
              and persistent LanceDB semantic memory.
            </p>
            <div className="flex justify-between items-center bg-black/40 rounded-lg p-3 border border-white/5">
              <span className="text-xs text-gray-400">Backend RSS Memory</span>
              <span className="text-xs font-mono text-emerald-400">
                {stats ? `${stats.rss_mb} MB` : "—"}
              </span>
            </div>
            <div className="flex justify-between items-center bg-black/40 rounded-lg p-3 border border-white/5 mt-2">
              <span className="text-xs text-gray-400">LSH Band / Row Config</span>
              <span className="text-xs font-mono text-emerald-400">
                {stats?.clustering
                  ? `${stats.clustering.num_bands} / ${stats.clustering.rows_per_band}`
                  : "16 / 8"}
              </span>
            </div>
            <div className="flex justify-between items-center bg-black/40 rounded-lg p-3 border border-white/5 mt-2">
              <span className="text-xs text-gray-400">LanceDB Vectors</span>
              <span className="text-xs font-mono text-purple-400">
                {stats ? `${stats.lancedb_count} saved` : "—"}
              </span>
            </div>

            <button
              type="button"
              onClick={handleClearDB}
              className="w-full mt-4 bg-red-500/10 hover:bg-red-500/20 text-red-400 border border-red-500/20 hover:border-red-500/40 py-2 rounded-lg text-sm font-semibold transition-all flex items-center justify-center gap-2"
            >
              <DatabaseZap className="w-4 h-4" />
              Purge Live Feed &amp; Clusters
            </button>
            <button
              type="button"
              onClick={handleClearLanceDB}
              className="w-full mt-2 bg-purple-500/10 hover:bg-purple-500/20 text-purple-400 border border-purple-500/20 hover:border-purple-500/40 py-2 rounded-lg text-sm font-semibold transition-all flex items-center justify-center gap-2"
            >
              <DatabaseZap className="w-4 h-4" />
              Flush LanceDB Vectors
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}
