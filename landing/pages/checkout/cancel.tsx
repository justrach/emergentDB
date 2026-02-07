import Head from "next/head";
import Link from "next/link";
import { motion } from "framer-motion";

export default function CheckoutCancel() {
  return (
    <>
      <Head>
        <title>Payment Cancelled — EmergentDB</title>
      </Head>

      <div className="max-w-2xl mx-auto px-6 py-24 text-center">
        <motion.div
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          className="glass-card p-12"
        >
          <div className="text-foreground/40 text-5xl mb-6">&#10007;</div>
          <h1 className="font-display text-3xl font-bold mb-4">Payment cancelled</h1>
          <p className="text-foreground/50 mb-8">
            No worries — you can upgrade anytime. Your data is safe.
          </p>
          <Link href="/pricing" className="btn-secondary">
            Back to Pricing
          </Link>
        </motion.div>
      </div>
    </>
  );
}
