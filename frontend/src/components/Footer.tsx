import Link from "next/link";

const navLinks = [
  { href: "/", label: "Home" },
  { href: "/docs", label: "Docs" },
  { href: "/pricing", label: "Pricing" },
  { href: "/contact", label: "Contact" },
];

export function Footer() {
  return (
    <footer className="border-t border-[var(--border)] py-12">
      <div className="max-w-6xl mx-auto px-6 flex flex-col md:flex-row items-center justify-between gap-6 text-sm text-[var(--foreground-subtle)]">
        <span className="font-semibold text-[var(--foreground)]">EmergentDB</span>
        <div className="flex items-center gap-6">
          {navLinks.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className="hover:text-[var(--foreground-muted)] transition-colors"
            >
              {link.label}
            </Link>
          ))}
          <a
            href="https://github.com/justrach/emergentDB"
            target="_blank"
            rel="noopener noreferrer"
            className="hover:text-[var(--foreground-muted)] transition-colors"
          >
            GitHub
          </a>
        </div>
      </div>
    </footer>
  );
}
