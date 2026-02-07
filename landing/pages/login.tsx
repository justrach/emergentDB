import Head from "next/head";
import { useState, FormEvent } from "react";
import { useRouter } from "next/router";
import { motion } from "framer-motion";
import { authClient } from "@/lib/auth-client";

export default function Login() {
  const router = useRouter();
  const plan = router.query.plan as string | undefined;
  const redirectPath = (router.query.redirect as string) || "/";
  const redirect = plan ? `${redirectPath}?plan=${plan}` : redirectPath;
  const [tab, setTab] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);

    try {
      if (tab === "signin") {
        const { error } = await authClient.signIn.email({ email, password });
        if (error) {
          setError(error.message || "Sign in failed");
          setLoading(false);
          return;
        }
      } else {
        const { error } = await authClient.signUp.email({ email, password, name });
        if (error) {
          setError(error.message || "Sign up failed");
          setLoading(false);
          return;
        }
      }
      router.push(redirect);
    } catch {
      setError("An unexpected error occurred");
      setLoading(false);
    }
  };

  return (
    <>
      <Head>
        <title>{tab === "signin" ? "Sign In" : "Sign Up"} — EmergentDB</title>
      </Head>

      <div className="max-w-md mx-auto px-6 py-24">
        <div className="text-center mb-8">
          <h1 className="font-display text-3xl font-bold">
            {tab === "signin" ? "Welcome back" : "Create an account"}
          </h1>
          <p className="mt-2 text-foreground/50 text-sm">
            {tab === "signin"
              ? "Sign in to your EmergentDB account"
              : "Get started with EmergentDB"}
          </p>
        </div>

        {/* Tabs */}
        <div className="flex gap-1 mb-8 p-1 bg-white/5 rounded-lg">
          <button
            onClick={() => setTab("signin")}
            className={`flex-1 text-sm font-display font-semibold py-2 rounded-md transition-colors ${
              tab === "signin" ? "bg-accent/10 text-accent" : "text-foreground/40 hover:text-foreground/60"
            }`}
          >
            Sign In
          </button>
          <button
            onClick={() => setTab("signup")}
            className={`flex-1 text-sm font-display font-semibold py-2 rounded-md transition-colors ${
              tab === "signup" ? "bg-accent/10 text-accent" : "text-foreground/40 hover:text-foreground/60"
            }`}
          >
            Sign Up
          </button>
        </div>

        <motion.form
          key={tab}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3 }}
          onSubmit={handleSubmit}
          className="glass-card p-8 space-y-5"
        >
          {tab === "signup" && (
            <div>
              <label htmlFor="name" className="block text-sm font-body text-foreground/60 mb-2">
                Name
              </label>
              <input
                id="name"
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full bg-white/5 border border-card-border rounded-lg px-4 py-3 text-sm text-foreground placeholder:text-foreground/30 focus:outline-none focus:border-accent/50 focus:ring-1 focus:ring-accent/20 transition-colors"
                placeholder="Your name"
              />
            </div>
          )}

          <div>
            <label htmlFor="email" className="block text-sm font-body text-foreground/60 mb-2">
              Email
            </label>
            <input
              id="email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full bg-white/5 border border-card-border rounded-lg px-4 py-3 text-sm text-foreground placeholder:text-foreground/30 focus:outline-none focus:border-accent/50 focus:ring-1 focus:ring-accent/20 transition-colors"
              placeholder="you@example.com"
            />
          </div>

          <div>
            <label htmlFor="password" className="block text-sm font-body text-foreground/60 mb-2">
              Password
            </label>
            <input
              id="password"
              type="password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full bg-white/5 border border-card-border rounded-lg px-4 py-3 text-sm text-foreground placeholder:text-foreground/30 focus:outline-none focus:border-accent/50 focus:ring-1 focus:ring-accent/20 transition-colors"
              placeholder="Min. 8 characters"
            />
          </div>

          {error && (
            <p className="text-red-400 text-sm">{error}</p>
          )}

          <button
            type="submit"
            disabled={loading}
            className="btn-primary w-full disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {loading ? "Loading..." : tab === "signin" ? "Sign In" : "Create Account"}
          </button>
        </motion.form>
      </div>
    </>
  );
}
