import Head from "next/head";
import Link from "next/link";
import { motion } from "framer-motion";

export default function CheckoutSuccess() {
  return (
    <>
      <Head>
        <title>Payment Successful — EmergentDB</title>
      </Head>

      <div className="max-w-2xl mx-auto px-6 py-24 text-center">
        <motion.div
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          className="glass-card p-12"
        >
          <div className="text-accent text-5xl mb-6">&#10003;</div>
          <h1 className="font-display text-3xl font-bold mb-4">Payment successful!</h1>
          <p className="text-foreground/50 mb-8">
            Your EmergentDB Pro subscription is now active. You&apos;re all set to start building.
          </p>
          <Link href="/docs" className="btn-primary">
            Go to Docs
          </Link>
        </motion.div>
      </div>
    </>
  );
}
