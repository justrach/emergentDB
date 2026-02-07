export default function PricingPage() {
  const tiers = [
    {
      name: "Open Source",
      price: "Free",
      period: "forever",
      description: "Full-featured vector database for developers and small teams.",
      features: [
        "All index types (HNSW, IVF, Flat, PQ)",
        "MAP-Elites auto-optimization",
        "SIMD-accelerated search",
        "REST API server",
        "On-disk persistence",
        "Community support",
      ],
      cta: "Get Started",
      href: "/docs",
      highlight: false,
    },
    {
      name: "Pro",
      price: "$49",
      period: "/month",
      description: "Priority support and advanced features for production workloads.",
      features: [
        "Everything in Open Source",
        "Priority email support",
        "Multi-collection namespaces",
        "Advanced monitoring dashboard",
        "Configuration snapshots",
        "SLA guarantees",
      ],
      cta: "Coming Soon",
      href: "#",
      highlight: true,
    },
    {
      name: "Enterprise",
      price: "Custom",
      period: "",
      description: "Dedicated infrastructure, custom SLAs, and hands-on support.",
      features: [
        "Everything in Pro",
        "Dedicated support engineer",
        "Custom deployment options",
        "Distributed multi-node setup",
        "SSO & audit logging",
        "On-premise installation",
      ],
      cta: "Contact Us",
      href: "/contact",
      highlight: false,
    },
  ];

  return (
    <div className="bg-[#09090B]">
      <section className="py-20 px-6">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-16">
            <span className="mono-label text-[var(--accent)]">Pricing</span>
            <h1 className="text-4xl md:text-5xl font-bold mt-4 mb-4">
              Start free, scale when ready
            </h1>
            <p className="text-zinc-400 text-lg max-w-2xl mx-auto">
              EmergentDB is open source and free to use. Pro and Enterprise plans add support and advanced features for production deployments.
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-6 max-w-5xl mx-auto">
            {tiers.map((tier) => (
              <div
                key={tier.name}
                className={`rounded-xl p-8 border transition-colors ${
                  tier.highlight
                    ? "bg-[#141419] border-[var(--accent)]/30 shadow-[0_0_30px_rgba(204,255,0,0.06)]"
                    : "bg-[#0e0e13] border-[#27272a] hover:border-[#3f3f46]"
                }`}
              >
                <h3 className="text-lg font-semibold mb-2">{tier.name}</h3>
                <div className="flex items-baseline gap-1 mb-2">
                  <span className={`text-4xl font-bold ${tier.highlight ? "text-[var(--accent)]" : ""}`}>
                    {tier.price}
                  </span>
                  {tier.period && (
                    <span className="text-zinc-500 text-sm">{tier.period}</span>
                  )}
                </div>
                <p className="text-sm text-zinc-400 mb-8">{tier.description}</p>

                <ul className="space-y-3 mb-8">
                  {tier.features.map((feature) => (
                    <li key={feature} className="flex items-start gap-2 text-sm text-zinc-300">
                      <svg
                        className={`w-4 h-4 mt-0.5 flex-shrink-0 ${tier.highlight ? "text-[var(--accent)]" : "text-zinc-500"}`}
                        fill="none"
                        viewBox="0 0 24 24"
                        stroke="currentColor"
                      >
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                      </svg>
                      {feature}
                    </li>
                  ))}
                </ul>

                <a
                  href={tier.href}
                  className={`block text-center py-3 rounded-full text-sm font-semibold transition-all duration-200 ${
                    tier.highlight
                      ? "bg-[var(--accent)] text-[#09090B] hover:shadow-[0_0_24px_rgba(204,255,0,0.25)] active:scale-95"
                      : "border border-[#27272a] text-white hover:bg-white/5 hover:border-white/20 active:scale-95"
                  } ${tier.cta === "Coming Soon" ? "opacity-60 pointer-events-none" : ""}`}
                >
                  {tier.cta}
                </a>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
