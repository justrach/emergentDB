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
    <div className="bg-[var(--background)]">
      <section className="py-20 px-6">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-16">
            <span className="mono-label text-[var(--foreground-muted)]">Pricing</span>
            <h1 className="text-4xl md:text-5xl font-bold mt-4 mb-4">
              Start free, scale when ready
            </h1>
            <p className="text-[var(--foreground-muted)] text-lg max-w-2xl mx-auto">
              EmergentDB is open source and free to use. Pro and Enterprise plans add support and advanced features for production deployments.
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-6 max-w-5xl mx-auto">
            {tiers.map((tier) => (
              <div
                key={tier.name}
                className={`rounded-xl p-8 border transition-colors ${
                  tier.highlight
                    ? "bg-[var(--background-secondary)] border-[var(--accent)]/20 shadow-[0_0_30px_rgba(0,0,0,0.06)]"
                    : "bg-[var(--background)] border-[var(--border)] hover:border-[var(--border-hover)]"
                }`}
              >
                <h3 className="text-lg font-semibold mb-2">{tier.name}</h3>
                <div className="flex items-baseline gap-1 mb-2">
                  <span className={`text-4xl font-bold ${tier.highlight ? "text-[var(--foreground)]" : ""}`}>
                    {tier.price}
                  </span>
                  {tier.period && (
                    <span className="text-[var(--foreground-subtle)] text-sm">{tier.period}</span>
                  )}
                </div>
                <p className="text-sm text-[var(--foreground-muted)] mb-8">{tier.description}</p>

                <ul className="space-y-3 mb-8">
                  {tier.features.map((feature) => (
                    <li key={feature} className="flex items-start gap-2 text-sm text-[var(--foreground-muted)]">
                      <svg
                        className={`w-4 h-4 mt-0.5 flex-shrink-0 ${tier.highlight ? "text-[var(--foreground)]" : "text-[var(--foreground-subtle)]"}`}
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
                  className={`block text-center py-3 rounded-lg text-sm font-semibold transition-all duration-200 ${
                    tier.highlight
                      ? "bg-[var(--accent)] text-[var(--accent-foreground)] hover:bg-[var(--accent-muted)] active:scale-95"
                      : "border border-[var(--border)] text-[var(--foreground)] hover:bg-[var(--background-secondary)] hover:border-[var(--border-hover)] active:scale-95"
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
