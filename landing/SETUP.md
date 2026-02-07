# EmergentDB Landing — Setup Guide

## Prerequisites

- Node.js 18+
- PostgreSQL 14+
- Stripe account (test mode for development)

## 1. Environment Variables

Copy the example env file and fill in your values:

```bash
cp .env.local.example .env.local
```

### Postgres

Create a database and set `DATABASE_URL`:

```bash
createdb emergentdb
# DATABASE_URL=postgresql://user:password@localhost:5432/emergentdb
```

### BetterAuth

Generate a secret:

```bash
openssl rand -base64 32
```

Set `BETTER_AUTH_SECRET` to the output and `BETTER_AUTH_URL` to your dev URL (default `http://localhost:3000`).

### Stripe

1. Go to [Stripe Dashboard](https://dashboard.stripe.com/test/apikeys)
2. Copy your **Publishable key** → `NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY`
3. Copy your **Secret key** → `STRIPE_SECRET_KEY`
4. Create a Product with a recurring Price in the Stripe Dashboard → copy the Price ID to `NEXT_PUBLIC_STRIPE_PRO_PRICE_ID`

## 2. Database Migrations

Run BetterAuth's CLI to generate and apply the auth schema:

```bash
npx @better-auth/cli generate  # generates SQL migration files
npx @better-auth/cli migrate   # applies migrations to your database
```

Or apply the generated SQL manually to your Postgres instance.

## 3. Install Dependencies

```bash
npm install
```

## 4. Run Development Server

```bash
npm run dev
```

The site will be available at `http://localhost:3000`.

## 5. Stripe Webhook (Local Development)

Install the [Stripe CLI](https://stripe.com/docs/stripe-cli) and forward events:

```bash
stripe listen --forward-to localhost:3000/api/webhooks/stripe
```

Copy the webhook signing secret from the output → `STRIPE_WEBHOOK_SECRET` in `.env.local`.

## 6. Verify

- Visit `http://localhost:3000` — grayscale theme, carousel, interactive hero
- Sign up at `/login` — creates account in Postgres
- Sign in — session appears in nav
- Click "Start Free Trial" on Pro tier → redirects to Stripe Checkout
- Webhook events log to your terminal via `stripe listen`
