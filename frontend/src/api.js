
export const API_BASE = (
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000"
).replace(/\/$/, "");

async function request(path, options = {}) {
  let response;

  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      cache: "no-store",
    });
  } catch {
    throw new Error(
      "Cannot connect to the OncoVista backend. Make sure FastAPI is running."
    );
  }

  const data = await response.json().catch(() => null);

  if (!response.ok) {
    throw new Error(
      data?.message || `Request failed (${response.status}).`
    );
  }

  if (!data) {
    throw new Error("Invalid response received from backend.");
  }

  return data;
}

export function getHealth() {
  return request("/api/health");
}

export function getModelInfo() {
  return request("/api/model/info");
}

export function getInputSchema() {
  return request("/api/input/schema");
}

export function predictCSV(file) {
  const formData = new FormData();
  formData.append("file", file);

  return request("/api/predict/csv", {
    method: "POST",
    body: formData,
  });
}

export function predictJSON(data) {
  return request("/api/predict/json", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(data),
  });
}

export function predictDemo() {
  return request("/api/predict/demo", {
    method: "POST",
  });
}

export function templateURL(type) {
  return `${API_BASE}/api/templates/${type}`;
}

export function downloadReport(report) {
  const blob = new Blob(
    [JSON.stringify(report, null, 2)],
    { type: "application/json" }
  );

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = `OncoVista_${report.report_id}.json`;

  document.body.appendChild(link);
  link.click();
  link.remove();

  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
