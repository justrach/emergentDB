import dynamic from "next/dynamic";
import { useEffect, useState, useRef } from "react";
import { motion, useInView } from "framer-motion";
import Link from "next/link";
import Head from "next/head";

const MapElitesViz = dynamic(() => import("@/components/MapElitesViz"), {
  ssr: false,
});

function AnimatedSection({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  const ref = useRef(null);
  const isInView = useInView(ref, { once: true, margin: "-80px" });

  return (
    <motion.div
      ref={ref}
      initial={{ opacity: 0, y: 32 }}
      animate={isInView ? { opacity: 1, y: 0 } : {}}
      transition={{ duration: 0.6, ease: "easeOut" }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

const features = [
  {
    icon: (
      <svg viewBox="0 0 24 24" className="w-8 h-8" fill="none" stroke="currentColor" strokeWidth={1.5}>
        <path d="M12 3v18m-6-6l6 6 6-6M4 8h16" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    ),
    title: "Self-Learning",
    description:
      "EmergentDB uses MAP-ELITES evolutionary algorithms to continuously restructure its index, discovering optimal configurations without manual tuning.",
  },
  {
    icon: (
      <svg viewBox="0 0 24 24" className="w-8 h-8" fill="none" stroke="currentColor" strokeWidth={1.5}>
        <path d="M13 10V3L4 14h7v7l9-11h-7z" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    ),
    title: "Lightning Fast",
    description:
      "Retrieval latencies measured in microseconds. The evolutionary process ensures your queries always hit the most efficient index paths.",
  },
  {
    icon: (
      <svg viewBox="0 0 24 24" className="w-8 h-8" fill="none" stroke="currentColor" strokeWidth={1.5}>
        <path d="M8 9l3 3-3 3m5 0h3M5 20h14a2 2 0 002-2V6a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    ),
    title: "Developer First",
    description:
      "A clean Python API that feels natural. Insert vectors, query by similarity, and let the database handle the rest. No PhD required.",
  },
];

export default function Home() {
  const [typed, setTyped] = useState("");
  const [showCursor, setShowCursor] = useState(true);
  const phrase = "at the speed of thought.";

  useEffect(() => {
    let i = 0;
    const interval = setInterval(() => {
      if (i <= phrase.length) {
        setTyped(phrase.slice(0, i));
        i++;
      } else {
        clearInterval(interval);
      }
    }, 60);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    const blink = setInterval(() => setShowCursor((v) => !v), 530);
    return () => clearInterval(blink);
  }, []);

  return (
    <>
      <Head>
        <title>EmergentDB — Self-Learning Vector Database</title>
        <meta name="description" content="A vector database that uses MAP-ELITES to restructure itself for optimal retrieval performance." />
      </Head>

      {/* Hero */}
      <section className="relative min-h-[90vh] flex items-center justify-center overflow-hidden">
        <div className="absolute inset-0 opacity-60">
          <MapElitesViz />
        </div>
        {/* Gradient overlay */}
        <div className="absolute inset-0 bg-gradient-to-b from-background/40 via-background/60 to-background pointer-events-none" />

        <div className="relative z-10 text-center px-6 max-w-3xl">
          <motion.h1
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.2 }}
            className="font-display text-5xl md:text-7xl font-bold tracking-tight leading-[1.1]"
          >
            Retrieval{" "}
            <span className="text-gradient">
              {typed}
              <span className={`${showCursor ? "opacity-100" : "opacity-0"} transition-opacity`}>
                |
              </span>
            </span>
          </motion.h1>

          <motion.p
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.5 }}
            className="mt-6 text-lg md:text-xl text-foreground/60 font-body max-w-xl mx-auto"
          >
            A self-learning vector database powered by MAP-ELITES. It evolves its own index structure to deliver the fastest possible queries.
          </motion.p>

          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.8 }}
            className="mt-10 flex items-center justify-center gap-4"
          >
            <Link href="/docs" className="btn-primary">
              Get Started
            </Link>
            <a
              href="https://github.com/justrach/emergentDB"
              target="_blank"
              rel="noopener noreferrer"
              className="btn-secondary"
            >
              View on GitHub
            </a>
          </motion.div>
        </div>
      </section>

      {/* Features */}
      <section className="py-24 px-6">
        <div className="max-w-6xl mx-auto">
          <AnimatedSection className="text-center mb-16">
            <h2 className="font-display text-3xl md:text-4xl font-bold">
              Why <span className="text-gradient">EmergentDB</span>?
            </h2>
            <p className="mt-4 text-foreground/50 max-w-lg mx-auto">
              Traditional vector databases rely on static indexes. EmergentDB evolves.
            </p>
          </AnimatedSection>

          <div className="grid md:grid-cols-3 gap-6">
            {features.map((feat) => (
              <AnimatedSection key={feat.title}>
                <div className="glass-card p-8 h-full hover:border-accent/20 transition-colors duration-300">
                  <div className="text-accent mb-4">{feat.icon}</div>
                  <h3 className="font-display text-xl font-semibold mb-3">{feat.title}</h3>
                  <p className="text-foreground/50 text-sm leading-relaxed">{feat.description}</p>
                </div>
              </AnimatedSection>
            ))}
          </div>
        </div>
      </section>

      {/* Enterprise Carousel */}
      <AnimatedSection className="py-24 px-6 overflow-hidden">
        <div className="max-w-6xl mx-auto text-center mb-12">
          <p className="text-sm font-display uppercase tracking-widest text-foreground/30">
            Trusted by innovative teams
          </p>
        </div>
        <div className="relative">
          <div className="flex whitespace-nowrap" style={{ animation: "marquee 30s linear infinite" }}>
            {[...Array(2)].map((_, setIdx) => (
              <div key={setIdx} className="flex shrink-0">
                {["Acme Corp", "Nexus AI", "Quantum Labs", "Vertex Systems", "Atlas Dynamics", "Helix Data", "Nova Research", "Cipher Tech"].map((name) => (
                  <span
                    key={`${setIdx}-${name}`}
                    className="inline-block px-12 text-2xl md:text-3xl font-display font-bold text-foreground/15 select-none"
                  >
                    {name}
                  </span>
                ))}
              </div>
            ))}
          </div>
          <div className="pointer-events-none absolute inset-y-0 left-0 w-24 bg-gradient-to-r from-background to-transparent" />
          <div className="pointer-events-none absolute inset-y-0 right-0 w-24 bg-gradient-to-l from-background to-transparent" />
        </div>
      </AnimatedSection>

      {/* CTA */}
      <AnimatedSection className="py-24 px-6">
        <div className="max-w-2xl mx-auto text-center glass-card p-12">
          <h2 className="font-display text-3xl font-bold mb-4">
            Ready to evolve your search?
          </h2>
          <p className="text-foreground/50 mb-8">
            Get started with EmergentDB in minutes. Open source and free to use.
          </p>
          <Link href="/docs" className="btn-primary">
            Read the Docs
          </Link>
        </div>
      </AnimatedSection>
    </>
  );
}
