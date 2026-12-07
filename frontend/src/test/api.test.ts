import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, apiFetch, describeApiError, getAccessToken, setAccessToken } from '../services/api';

describe('api client', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    setAccessToken(null);
  });

  it('attaches the bearer token and parses a successful response', async () => {
    setAccessToken('test-token');
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ id: 7, role: 'Analyst' }), { status: 200 }),
    );
    vi.stubGlobal('fetch', fetchMock);

    const result = await apiFetch<{ id: number; role: string }>('/users/me');

    expect(result).toEqual({ id: 7, role: 'Analyst' });
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/v1/users/me',
      expect.objectContaining({
        headers: expect.any(Headers),
      }),
    );
    const headers = fetchMock.mock.calls[0][1].headers as Headers;
    expect(headers.get('Authorization')).toBe('Bearer test-token');
  });

  it('converts FastAPI validation details into an ApiError', async () => {
    const detail = [{ loc: ['body', 'upload_id'], msg: 'Input should be greater than 0' }];
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail }), { status: 422, statusText: 'Unprocessable Entity' }),
      ),
    );

    await expect(apiFetch('/predict', { method: 'POST' })).rejects.toMatchObject({
      status: 422,
      message: 'body.upload_id: Input should be greater than 0',
    });
  });

  it('describes authentication, validation and model-unavailable errors separately', () => {
    expect(describeApiError(new ApiError('bad token', 401))).toMatchObject({
      title: 'Authentication required',
    });
    expect(describeApiError(new ApiError('bad input', 422))).toMatchObject({
      title: 'Validation failed',
    });
    expect(describeApiError(new ApiError('no model', 503))).toMatchObject({
      title: 'Model unavailable',
    });
  });

  it('reads and clears the stored token', () => {
    setAccessToken('abc');
    expect(getAccessToken()).toBe('abc');
    setAccessToken(null);
    expect(getAccessToken()).toBeNull();
  });

  it('uses VITE_API_BASE_URL for production requests when set', async () => {
    vi.resetModules();
    vi.stubEnv('VITE_API_BASE_URL', 'https://api.example.test');
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ id: 1 }), { status: 200 }),
    );
    vi.stubGlobal('fetch', fetchMock);

    const { apiFetch: fetchWithBase } = await import('../services/api');
    await fetchWithBase('/users/me');

    expect(fetchMock).toHaveBeenCalledWith(
      'https://api.example.test/api/v1/users/me',
      expect.objectContaining({ credentials: 'omit' }),
    );
  });
});
