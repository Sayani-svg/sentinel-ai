import type { PredictionResponse, TokenResponse, UploadResponse, User } from '../types';

// Point production builds at the deployed backend with VITE_API_BASE_URL, for
// example "https://sentinel-api.onrender.com". When it is unset the client keeps
// the relative "/api/v1" root, which the Vite dev server proxies to the local
// backend and Vitest exercises directly.
const configuredBase = (import.meta.env.VITE_API_BASE_URL ?? '').trim().replace(/\/+$/, '');
const API_ROOT = configuredBase.endsWith('/api/v1')
  ? configuredBase
  : `${configuredBase}/api/v1`;
const TOKEN_KEY = 'sentinel-ai.access-token';

export function setAccessToken(token: string | null): void {
  try {
    if (token) {
      localStorage.setItem(TOKEN_KEY, token);
    } else {
      localStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    return;
  }
}

export function getAccessToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

function formatDetail(detail: unknown, statusText: string): string {
  if (typeof detail === 'string' && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail)) {
    const parts = detail.map((item) => {
      if (item && typeof item === 'object') {
        const record = item as { loc?: unknown[]; msg?: unknown };
        const location = Array.isArray(record.loc) ? record.loc.join('.') : 'body';
        return `${location}: ${String(record.msg ?? 'Invalid value')}`;
      }
      return String(item);
    });
    return parts.join('; ');
  }
  if (detail && typeof detail === 'object') {
    return JSON.stringify(detail);
  }
  return statusText || 'The backend rejected this request.';
}

async function readBody(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) {
    return null;
  }
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers);
  const token = getAccessToken();
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  if (options.body !== undefined && !(options.body instanceof FormData)) {
    headers.set('Content-Type', 'application/json');
  }

  let response: Response;
  try {
    response = await fetch(`${API_ROOT}${path}`, {
      ...options,
      headers,
      credentials: 'omit',
    });
  } catch (error) {
    throw new ApiError(
      `Could not reach the backend: ${error instanceof Error ? error.message : 'network error'}`,
      0,
    );
  }

  const body = await readBody(response);
  if (!response.ok) {
    const detail =
      body && typeof body === 'object' && 'detail' in body
        ? (body as { detail: unknown }).detail
        : body;
    throw new ApiError(
      formatDetail(detail, response.statusText),
      response.status,
      detail,
    );
  }

  return body as T;
}

function jsonBody(value: unknown): string {
  return JSON.stringify(value);
}

export const api = {
  register(payload: { name: string; email: string; password: string }) {
    return apiFetch<User>('/auth/register', {
      method: 'POST',
      body: jsonBody(payload),
    });
  },
  login(payload: { email: string; password: string }) {
    return apiFetch<TokenResponse>('/auth/login', {
      method: 'POST',
      body: jsonBody(payload),
    });
  },
  getCurrentUser() {
    return apiFetch<User>('/users/me');
  },
  uploadLog(file: File) {
    const form = new FormData();
    form.append('file', file);
    return apiFetch<UploadResponse>('/upload/logs', {
      method: 'POST',
      body: form,
    });
  },
  predict(uploadId: number) {
    return apiFetch<PredictionResponse>('/predict', {
      method: 'POST',
      body: jsonBody({ upload_id: uploadId }),
    });
  },
};

export function describeApiError(error: unknown): { title: string; message: string } {
  if (error instanceof ApiError) {
    const titles: Record<number, string> = {
      401: 'Authentication required',
      403: 'Not permitted',
      404: 'Upload not found',
      409: 'Upload not ready',
      410: 'Stored log unavailable',
      413: 'File too large',
      415: 'Unsupported file type',
      422: 'Validation failed',
      503: 'Model unavailable',
      500: 'Backend error',
    };
    const hints: Record<number, string> = {
      401: 'Your token is missing, invalid or expired. Sign in again and retry.',
      403: 'Detection requires an Analyst or Admin account. Viewer accounts cannot run predictions.',
      503: 'The active model artifact could not be used and rules fallback is disabled.',
    };
    return {
      title: titles[error.status] ?? 'Request failed',
      message: hints[error.status] ?? error.message,
    };
  }
  return {
    title: 'Unexpected error',
    message: error instanceof Error ? error.message : 'The request could not be completed.',
  };
}
