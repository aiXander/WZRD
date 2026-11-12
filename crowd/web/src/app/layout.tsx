import type { Metadata, Viewport } from "next";
import { Sixtyfour, Space_Grotesk, Space_Mono } from "next/font/google";
import "./globals.css";

// "Chrome Signal", the GLITCH residency's look: a scanline pixel face for display, a grotesk for reading, a mono for the HUD.
const sixtyfour = Sixtyfour({ weight: "400", subsets: ["latin"], variable: "--font-sixtyfour" });
const grotesk = Space_Grotesk({ weight: ["400", "500", "700"], subsets: ["latin"], variable: "--font-grotesk" });
const mono = Space_Mono({ weight: ["400", "700"], subsets: ["latin"], variable: "--font-mono-hud" });

export const metadata: Metadata = {
  title: "Paint the wall",
  robots: { index: false, follow: false },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#060609",
  colorScheme: "dark",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  // No lang on <html>: the root layout can't see the gig. The gig page marks its own (`gig.lang`); a hard-coded "en"
  // made browsers offer to translate a Dutch page.
  return (
    <html className={`${sixtyfour.variable} ${grotesk.variable} ${mono.variable}`}>
      <body>{children}</body>
    </html>
  );
}
