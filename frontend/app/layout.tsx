import type { Metadata } from "next";
import AppChrome from "./components/app-chrome";
import "./globals.css";

export const metadata: Metadata = {
  title: "Simplay",
  description: "Turn a hummed melody into MIDI",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <AppChrome>{children}</AppChrome>
      </body>
    </html>
  );
}
