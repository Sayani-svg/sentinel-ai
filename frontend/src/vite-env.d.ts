/// <reference types="vite/client" />

interface ImportMetaEnv {
  /**
   * Backend origin for production builds, optionally including the "/api/v1"
   * prefix. Leave unset in development so requests stay relative and the Vite
   * dev-server proxy forwards them to the local backend.
   */
  readonly VITE_API_BASE_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
