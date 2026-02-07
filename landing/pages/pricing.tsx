import Head from "next/head";
import { useState } from "react";
import { useRouter } from "next/router";
import { motion } from "framer-motion";
import { useAuth } from "@/lib/AuthContext";

const tiers = [
  {
    name: "Free",
    price: "$0",
    period: "forever",
    description: "For side projects and experimentation.",
    features: [
      "Up to 100K vectors",
      "Single node",
      "Community support",
      "Full MAP-ELITES optimization",
      "Python SDK",
    ],
    cta: "Get Started",
    highlighted: false,
    action: "docs" as const,
  },
  {
    name: "Pro",
    price: "$49",
    period: "/month",
    description: "For production workloads that need scale.",
    features: [
      "Up to 10M vectors",
      "Multi-node clustering",
      "Priority support",
      "Advanced analytics dashboard",
      "Custom behavioral dimensions",
      "99.9% uptime SLA",
    ],
    cta: "Start Free Trial",
    highlighted: true,
    action: "checkout" as const,
    priceId: process.env.NEXT_PUBLIC_STRIPE_PRO_PRICE_ID || "price_placeholder",
  },
  {
    name: "Enterprise",
    price: "Custom",
    period: "",
    description: "For organizations with demanding requirements.",
    features: [
      "Unlimited vectors",
      "Dedicated infrastructure",
      "24/7 premium support",
      "Custom integrations",
      "On-premise deployment",
      "SOC 2 compliance",
    ],
    cta: "Contact Sales",
    highlighted: false,
    action: "contact" as const,
  },
];

export default function Pricing() {
  const router = useRouter();
  const { user } = useAuth();
  const [loadingTier, setLoadingTier] = useState<string | null>(null);

  const handleTierClick = async (tier: typeof tiers[number]) => {
    if (tier.action === "docs") {
      router.push("/docs");
      return;
    }
    if (tier.action === "contact") {
      router.push("/contact");
      return;
    }

    // Pro tier — checkout
    if (!user) {
      router.push(`/login?redirect=/pricing&plan=pro`);
      return;
    }

    setLoadingTier(tier.name);
    try {
      const res = await fetch("/api/checkout/create-session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          priceId: tier.priceId,
          userId: user.id,
          userEmail: user.email,
        }),
      });
      const { url, error } = await res.json();
      if (error || !url) {
        console.error(error);
        setLoadingTier(null);
        return;
      }
      window.location.href = url;
    } catch (err) {
      console.error(err);
    }
    setLoadingTier(null);
  };

  return (
    <>
      <Head>
        <title>Pricing — EmergentDB</title>
      </Head>

      <div className="max-w-6xl mx-auto px-6 py-24">
        <div className="text-center mb-16">
          <h1 className="font-display text-4xl md:text-5xl font-bold">
            Simple, transparent <span className="text-gradient">pricing</span>
          </h1>
          <p className="mt-4 text-foreground/50 max-w-lg mx-auto">
            Start free. Scale when you need to.
          </p>
        </div>

        <div className="grid md:grid-cols-3 gap-6">
          {tiers.map((tier, i) => (
            <motion.div
              key={tier.name}
              initial={{ opacity: 0, y: 24 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: i * 0.1 }}
              className={`glass-card p-8 flex flex-col ${
                tier.highlighted ? "border-accent/30 shadow-[0_0_40px_rgba(204,255,0,0.08)]" : ""
              }`}
            >
              {tier.highlighted && (
                <span className="text-xs font-display font-semibold text-accent bg-accent/10 px-3 py-1 rounded-full self-start mb-4">
                  Most Popular
                </span>
              )}
              <h3 className="font-display text-xl font-bold">{tier.name}</h3>
              <div className="mt-4 mb-2">
                <span className="font-display text-4xl font-bold">{tier.price}</span>
                <span className="text-foreground/40 text-sm ml-1">{tier.period}</span>
              </div>
              <p className="text-foreground/50 text-sm mb-6">{tier.description}</p>

              <ul className="space-y-3 mb-8 flex-1">
                {tier.features.map((feat) => (
                  <li key={feat} className="flex items-start gap-2 text-sm text-foreground/60">
                    <svg className="w-4 h-4 mt-0.5 text-accent flex-shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2}>
                      <path d="M5 13l4 4L19 7" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                    {feat}
                  </li>
                ))}
              </ul>

              <button
                onClick={() => handleTierClick(tier)}
                disabled={loadingTier === tier.name}
                className={`${tier.highlighted ? "btn-primary" : "btn-secondary"} w-full disabled:opacity-50`}
              >
                {loadingTier === tier.name ? (
                  <span className="flex items-center justify-center gap-2">
                    <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                    </svg>
                    Processing...
                  </span>
                ) : (
                  tier.cta
                )}
              </button>
            </motion.div>
          ))}
        </div>
      </div>
    </>
  );
}
