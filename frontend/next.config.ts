import type { NextConfig } from "next";
import path from "path";

const isDev = process.env.NODE_ENV === "development";

const nextConfig: NextConfig = {
  output: isDev ? undefined : "export",
  trailingSlash: true,
  // Needed for Turbopack to resolve local linked/file dependencies in a monorepo.
  outputFileTracingRoot: path.join(__dirname, ".."),
  transpilePackages: ["hyper-scatter"],
  images: {
    unoptimized: true,
  },
  // Proxy API calls to backend during development
  async rewrites() {
    if (!isDev) {
      return [];
    }

    return [
      {
        source: "/api/:path*",
        destination: "http://127.0.0.1:6263/api/:path*",
      },
    ];
  },
};

export default nextConfig;
