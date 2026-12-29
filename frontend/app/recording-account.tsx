"use client";

import { Fragment, useEffect, useState, type ReactNode } from "react";
import { getApp, getApps, initializeApp } from "firebase/app";
import { getAuth, GoogleAuthProvider, onAuthStateChanged, signInWithPopup, signOut, type User } from "firebase/auth";

const privateMode = process.env.NEXT_PUBLIC_PRIVATE_RECORDINGS === "1";
const projectId = process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID;

const apiKey = process.env.NEXT_PUBLIC_FIREBASE_API_KEY;
const appId = process.env.NEXT_PUBLIC_FIREBASE_APP_ID;
const configured = Boolean(projectId && apiKey && appId);

function auth() {
  const app = getApps().length ? getApp() : initializeApp({
    projectId,
    apiKey,
    appId,
    authDomain: `${projectId}.firebaseapp.com`,
  });
  return getAuth(app);
}

type Props = { children: (fetcher: typeof fetch, privateRecording: boolean) => ReactNode };

export function RecordingAccount({ children }: Props) {
  const [session, setSession] = useState<{ user: User | null; signal: AbortSignal }>();
  const user = session?.user;
  const [error, setError] = useState("");

  useEffect(() => {
    if (!privateMode || !configured) return;
    let controller = new AbortController();
    const unsubscribe = onAuthStateChanged(auth(), next => {
      controller.abort();
      controller = new AbortController();
      setSession({ user: next, signal: controller.signal });
      setError("");
    }, () => {
      controller.abort();
      setSession(undefined);
      setError("Sign-in is unavailable.");
    });
    return () => { unsubscribe(); controller.abort(); };
  }, []);

  if (!privateMode) return children(fetch, false);
  if (!configured) return <p role="alert">Sign-in is unavailable. Check the Firebase web configuration.</p>;

  async function changeAccount() {
    setError("");
    try {
      if (user) await signOut(auth());
      else await signInWithPopup(auth(), new GoogleAuthProvider());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Google sign-in could not be completed.");
    }
  }

  const accountFetch: typeof fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input), window.location.origin);
    if (url.origin !== window.location.origin || !url.pathname.startsWith("/api/")) {
      throw new Error("The private recorder requires a same-origin API.");
    }
    if (!user || auth().currentUser !== user) throw new Error("Sign in again to continue.");
    const headers = new Headers(init?.headers);
    headers.set("Authorization", `Bearer ${await user.getIdToken()}`);
    if (auth().currentUser !== user) throw new Error("Your account has changed.");
    const signal = init?.signal ? AbortSignal.any([init.signal, session.signal]) : session.signal;
    return fetch(input, { ...init, headers, signal, cache: "no-store", redirect: "error" });
  };

  return <>
    <section aria-label="Recording account">
      {user && <span>{user.email ?? user.displayName} </span>}
      {user !== undefined ? <button onClick={() => void changeAccount()}>{user ? "Sign out" : "Sign in with Google"}</button>
        : !error && <p>Checking sign-in…</p>}
      {error && <p role="alert">{error}</p>}
    </section>
    {user && <Fragment key={user.uid}>{children(accountFetch, true)}</Fragment>}
  </>;
}
