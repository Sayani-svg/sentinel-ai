import { api, setAccessToken } from './api';

export async function login(email: string, password: string) {
  const token = await api.login({ email, password });
  setAccessToken(token.access_token);
  return token;
}

export async function register(name: string, email: string, password: string) {
  return api.register({ name, email, password });
}

export function logout(): void {
  setAccessToken(null);
}

export async function fetchCurrentUser() {
  return api.getCurrentUser();
}
