"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const publicPaths = new Set(["/", "/about", "/how-it-works", "/hum-song", "/chords"]);

function PublicHeader() {
  return (
    <header className="public-header">
      <div className="public-brand">
        <Link href="/" aria-label="Simplay home"><strong>Simplay</strong></Link>
        <span>play it simple</span>
      </div>
      <nav className="public-nav" aria-label="Simplay navigation">
        <Link href="/about">About</Link>
        <Link href="/how-it-works">How It Works</Link>
        <Link href="/hum-song">Hum <span aria-hidden="true">→</span> Song</Link>
        <Link href="/chords">Get Chords</Link>
      </nav>
    </header>
  );
}

function DevelopmentHeader() {
  return (
    <nav className="mode-nav" aria-label="Development navigation">
      <Link href="/evaluation">Evaluation Mode</Link>
      <Link href="/evaluation/validation">Guided Validation</Link>
      <Link href="/evaluation/pipelines">Pipeline Listening</Link>
      <Link href="/evaluation/hybrid">Hybrid A/C</Link>
      <Link href="/evaluation/recovery">CREPE Recovery A/E</Link>
      <Link href="/evaluation/batch">Batch Evaluation</Link>
      <Link href="/evaluation/onset-timing-audit">Onset Timing Audit</Link>
    </nav>
  );
}

export default function AppChrome({ children }: Readonly<{ children: React.ReactNode }>) {
  const pathname = usePathname();
  const isPublic = publicPaths.has(pathname);
  const isHome = pathname === "/";
  return (
    <div className={isPublic ? `public-shell${isHome ? " public-home" : ""}` : "development-shell"}>
      {isPublic ? <PublicHeader /> : <DevelopmentHeader />}
      {children}
    </div>
  );
}
