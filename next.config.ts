import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactCompiler: true,
  // Use webpack for builds (Turbopack has issues with @mediapipe/pose)
  webpack: (config) => {
    config.resolve.alias = {
      ...config.resolve.alias,
      // Ignore @mediapipe/pose - it's optional and we use WASM backend instead
      '@mediapipe/pose': false,
    };
    return config;
  },
};

export default nextConfig;
