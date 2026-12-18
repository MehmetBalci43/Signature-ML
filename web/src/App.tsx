import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Eye,
  FileCheck2,
  Layers,
  Loader2,
  PenTool,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Shuffle,
  Sliders,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react";
import type { DemoDataset, HealthResponse, VerifyResponse } from "./types";

type InputMode = "demo" | "upload";
type ViewerTab = "heatmap" | "alignment" | "preprocess";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasets, setDatasets] = useState<DemoDataset[]>([]);
  const [mode, setMode] = useState<InputMode>("demo");

  // Demo state
  const [selectedDataset, setSelectedDataset] = useState<string>("bhsig260_test");
  const [selectedWriter, setSelectedWriter] = useState<string>("");
  const [kRefs, setKRefs] = useState<number>(5);
  const [testKind, setTestKind] = useState<"genuine" | "forgery">("forgery");
  const [testIndex, setTestIndex] = useState<number>(0);

  // Upload state
  const [refFiles, setRefFiles] = useState<File[]>([]);
  const [testFile, setTestFile] = useState<File | null>(null);

  // Result & viewer state
  const [result, setResult] = useState<VerifyResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<ViewerTab>("heatmap");
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(70);
  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [hoveredRank, setHoveredRank] = useState<number | null>(null);

  const currentDatasetObj = useMemo(
    () => datasets.find((d) => d.id === selectedDataset) ?? datasets[0],
    [datasets, selectedDataset]
  );

  // Load health + demo catalog on mount
  useEffect(() => {
    Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/demo/catalog").then((r) => r.json()),
    ])
      .then(([h, cat]) => {
        setHealth(h);
        const dsList: DemoDataset[] = cat.datasets ?? [];
        setDatasets(dsList);
        if (dsList.length > 0) {
          const ds = dsList[0];
          setSelectedDataset(ds.id);
          if (ds.writers.length > 0) {
            const w = ds.writers[0].writer_id;
            setSelectedWriter(w);
            runDemoVerify(ds.id, w, 5, "forgery", 0);
          }
        }
      })
      .catch(() => {
        setError("Backend API (/api/health) bağlanamadı. FastAPI sunucusunun çalıştığından emin olun.");
      });
  }, []);

  async function runDemoVerify(
    dsId = selectedDataset,
    writerId = selectedWriter,
    k = kRefs,
    kind = testKind,
    idx = testIndex
  ) {
    if (!writerId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/demo/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset: dsId,
          writer_id: writerId,
          k_refs: k,
          test_kind: kind,
          test_index: idx,
        }),
      });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || "Doğrulama başarısız oldu.");
      }
      const data: VerifyResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Beklenmeyen bir hata oluştu.");
    } finally {
      setLoading(false);
    }
  }

  async function runUploadVerify() {
    if (refFiles.length < 1 || !testFile) {
      setError("Lütfen en az 1 (önerilen 3–5) referans imza ve 1 test imzası seçin.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      refFiles.slice(0, 5).forEach((f) => form.append("refs", f));
      form.append("test", testFile);
      const res = await fetch("/api/verify", { method: "POST", body: form });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || "Doğrulama başarısız oldu.");
      }
      const data: VerifyResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Beklenmeyen bir hata oluştu.");
    } finally {
      setLoading(false);
    }
  }

  function handleDatasetChange(newDsId: string) {
    setSelectedDataset(newDsId);
    const ds = datasets.find((d) => d.id === newDsId);
    const firstW = ds?.writers[0]?.writer_id ?? "";
    setSelectedWriter(firstW);
    setTestIndex(0);
    if (firstW) runDemoVerify(newDsId, firstW, kRefs, testKind, 0);
  }

  function handleRandomExample() {
    if (!currentDatasetObj || currentDatasetObj.writers.length === 0) return;
    const rw =
      currentDatasetObj.writers[Math.floor(Math.random() * currentDatasetObj.writers.length)];
    const rKind: "genuine" | "forgery" = Math.random() < 0.5 ? "genuine" : "forgery";
    const rIdx = Math.floor(Math.random() * 15);
    setSelectedWriter(rw.writer_id);
    setTestKind(rKind);
    setTestIndex(rIdx);
    runDemoVerify(currentDatasetObj.id, rw.writer_id, kRefs, rKind, rIdx);
  }

  function onRefFilesSelected(e: React.ChangeEvent<HTMLInputElement>) {
    if (!e.target.files) return;
    const incoming = Array.from(e.target.files);
    setRefFiles((prev) => [...prev, ...incoming].slice(0, 5));
  }

  const isPredictionCorrect = useMemo(() => {
    if (!result || !result.ground_truth) return null;
    const isGenuineGT = result.ground_truth.startsWith("Gerçek");
    return (isGenuineGT && result.decision === "ACCEPT") || (!isGenuineGT && result.decision === "REJECT");
  }, [result]);

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navbar */}
      <header className="border-b border-slate-800/80 bg-slate-950/90 backdrop-blur sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-indigo-500/15 border border-indigo-400/30 flex items-center justify-center text-indigo-400">
              <PenTool className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white">
                Signature-ML
              </h1>
              <p className="text-xs text-slate-400">
                Yazardan Bağımsız Offline İmza Doğrulama & Görsel Analiz
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {health ? (
              <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/25 text-xs text-emerald-300">
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                <span>ResNet18 + Shrinkage ({health.device.toUpperCase()})</span>
                {health.cpu_latency_ms_k3 && (
                  <span className="text-emerald-400/80">• ~{Math.round(health.cpu_latency_ms_k3)} ms</span>
                )}
              </div>
            ) : (
              <div className="px-3 py-1.5 rounded-full bg-slate-800 text-xs text-slate-400">
                Bağlanıyor...
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Mandatory Disclaimer Banner */}
      <div className="bg-amber-500/10 border-b border-amber-500/20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-2 flex items-center gap-2 text-xs text-amber-200/90">
          <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
          <span>
            <strong>Karar Destek Uyarısı:</strong> Bu sistem yalnızca karar destek amaçlıdır; adli inceleme veya bilirkişi değerlendirmesinin yerine geçmez.
          </span>
        </div>
      </div>

      {/* Main Content */}
      <main className="max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 grid grid-cols-1 lg:grid-cols-12 gap-6 flex-1">
        {/* LEFT PANEL: Input Controls */}
        <section className="lg:col-span-4 space-y-5">
          <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-5 space-y-5 shadow-xl">
            {/* Mode Switch */}
            <div className="grid grid-cols-2 p-1 rounded-xl bg-slate-950 border border-slate-800">
              <button
                onClick={() => setMode("demo")}
                className={`py-2 px-3 rounded-lg text-xs font-medium transition ${
                  mode === "demo"
                    ? "bg-indigo-600 text-white shadow"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Hazır Veri Seti
              </button>
              <button
                onClick={() => setMode("upload")}
                className={`py-2 px-3 rounded-lg text-xs font-medium transition ${
                  mode === "upload"
                    ? "bg-indigo-600 text-white shadow"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                İmza Yükle
              </button>
            </div>

            {mode === "demo" ? (
              <div className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-1.5">
                    Veri Seti (Modelin Görmediği Yazarlar)
                  </label>
                  <select
                    value={selectedDataset}
                    onChange={(e) => handleDatasetChange(e.target.value)}
                    className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3 py-2.5 text-sm text-slate-100 focus:outline-none focus:border-indigo-500"
                  >
                    {datasets.map((ds) => (
                      <option key={ds.id} value={ds.id}>
                        {ds.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-medium text-slate-400 mb-1.5">
                      Yazar ID
                    </label>
                    <select
                      value={selectedWriter}
                      onChange={(e) => {
                        setSelectedWriter(e.target.value);
                        setTestIndex(0);
                        runDemoVerify(selectedDataset, e.target.value, kRefs, testKind, 0);
                      }}
                      className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3 py-2.5 text-sm text-slate-100 focus:outline-none focus:border-indigo-500"
                    >
                      {(currentDatasetObj?.writers ?? []).map((w) => (
                        <option key={w.writer_id} value={w.writer_id}>
                          {w.writer_id}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="block text-xs font-medium text-slate-400 mb-1.5">
                      Referans Sayısı (k)
                    </label>
                    <div className="grid grid-cols-3 gap-1.5">
                      {[3, 4, 5].map((k) => (
                        <button
                          key={k}
                          onClick={() => {
                            setKRefs(k);
                            runDemoVerify(selectedDataset, selectedWriter, k, testKind, testIndex);
                          }}
                          className={`py-2 rounded-xl text-sm font-medium border transition ${
                            kRefs === k
                              ? "bg-indigo-600/20 border-indigo-500 text-indigo-300"
                              : "bg-slate-950 border-slate-800 text-slate-400 hover:border-slate-700"
                          }`}
                        >
                          {k}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-1.5">
                    Test İmzası Türü
                  </label>
                  <div className="grid grid-cols-2 gap-2">
                    <button
                      onClick={() => {
                        setTestKind("genuine");
                        setTestIndex(0);
                        runDemoVerify(selectedDataset, selectedWriter, kRefs, "genuine", 0);
                      }}
                      className={`py-2.5 px-3 rounded-xl text-xs font-medium border flex items-center justify-center gap-1.5 transition ${
                        testKind === "genuine"
                          ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-300"
                          : "bg-slate-950 border-slate-800 text-slate-400 hover:border-slate-700"
                      }`}
                    >
                      <CheckCircle2 className="w-4 h-4" />
                      Gerçek İmza
                    </button>
                    <button
                      onClick={() => {
                        setTestKind("forgery");
                        setTestIndex(0);
                        runDemoVerify(selectedDataset, selectedWriter, kRefs, "forgery", 0);
                      }}
                      className={`py-2.5 px-3 rounded-xl text-xs font-medium border flex items-center justify-center gap-1.5 transition ${
                        testKind === "forgery"
                          ? "bg-rose-500/15 border-rose-500/50 text-rose-300"
                          : "bg-slate-950 border-slate-800 text-slate-400 hover:border-slate-700"
                      }`}
                    >
                      <XCircle className="w-4 h-4" />
                      Sahte (Taklit)
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2 pt-1">
                  <span className="text-xs text-slate-400">Örnek #{testIndex + 1}</span>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => {
                        const next = Math.max(0, testIndex - 1);
                        setTestIndex(next);
                        runDemoVerify(selectedDataset, selectedWriter, kRefs, testKind, next);
                      }}
                      className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-300 hover:border-slate-600"
                    >
                      ← Önceki
                    </button>
                    <button
                      onClick={() => {
                        const next = testIndex + 1;
                        setTestIndex(next);
                        runDemoVerify(selectedDataset, selectedWriter, kRefs, testKind, next);
                      }}
                      className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-300 hover:border-slate-600"
                    >
                      Sonraki →
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5 pt-2">
                  <button
                    onClick={() => runDemoVerify()}
                    disabled={loading}
                    className="py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-sm font-medium flex items-center justify-center gap-2 transition"
                  >
                    {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
                    Analiz Et
                  </button>
                  <button
                    onClick={handleRandomExample}
                    disabled={loading}
                    className="py-2.5 px-4 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-100 text-sm font-medium flex items-center justify-center gap-2 transition"
                  >
                    <Shuffle className="w-4 h-4" />
                    Rastgele
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-2">
                    1. Referans İmzalar (3–5 gerçek imza)
                  </label>
                  <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-700 hover:border-indigo-500/60 rounded-xl p-4 cursor-pointer bg-slate-950/60 transition">
                    <Upload className="w-5 h-5 text-slate-400 mb-1" />
                    <span className="text-xs text-slate-300">PNG, JPG veya TIF seçin</span>
                    <span className="text-[11px] text-slate-500 mt-0.5">{refFiles.length}/5 yüklendi</span>
                    <input
                      type="file"
                      accept="image/*,.tif,.tiff"
                      multiple
                      onChange={onRefFilesSelected}
                      className="hidden"
                    />
                  </label>
                  {refFiles.length > 0 && (
                    <div className="mt-2 space-y-1">
                      {refFiles.map((f, i) => (
                        <div
                          key={`${f.name}-${i}`}
                          className="flex items-center justify-between text-xs bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5"
                        >
                          <span className="truncate text-slate-300">
                            Ref #{i + 1}: {f.name}
                          </span>
                          <button
                            onClick={() => setRefFiles((prev) => prev.filter((_, idx) => idx !== i))}
                            className="text-slate-500 hover:text-rose-400 ml-2"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-2">
                    2. Doğrulanacak Test İmzası (1 adet)
                  </label>
                  <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-700 hover:border-indigo-500/60 rounded-xl p-4 cursor-pointer bg-slate-950/60 transition">
                    <FileCheck2 className="w-5 h-5 text-slate-400 mb-1" />
                    <span className="text-xs text-slate-300">
                      {testFile ? testFile.name : "Test imzasını seçin"}
                    </span>
                    <input
                      type="file"
                      accept="image/*,.tif,.tiff"
                      onChange={(e) => setTestFile(e.target.files?.[0] ?? null)}
                      className="hidden"
                    />
                  </label>
                </div>

                <button
                  onClick={runUploadVerify}
                  disabled={loading || refFiles.length === 0 || !testFile}
                  className="w-full py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-sm font-medium flex items-center justify-center gap-2 transition"
                >
                  {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Eye className="w-4 h-4" />}
                  İmzayı Doğrula & Analiz Et
                </button>
              </div>
            )}
          </div>

          {/* Model Metrics Info Card */}
          <div className="rounded-2xl bg-slate-900/50 border border-slate-800/80 p-4 space-y-2 text-xs text-slate-400">
            <div className="font-medium text-slate-200 flex items-center gap-2">
              <Cpu className="w-4 h-4 text-indigo-400" />
              Model Performans Özeti (M4 Kalibre)
            </div>
            <div className="flex justify-between">
              <span>BHSig260 Test (k=5, Skilled):</span>
              <span className="text-emerald-400 font-medium">EER %6.14 • AUC 0.986</span>
            </div>
            <div className="flex justify-between">
              <span>CEDAR Zero-Shot (k=5, Latin):</span>
              <span className="text-indigo-300 font-medium">EER %12.69 • AUC 0.945</span>
            </div>
          </div>
        </section>

        {/* RIGHT PANEL: Decision & Interactive Explainability */}
        <section className="lg:col-span-8 space-y-5">
          {error && (
            <div className="rounded-2xl bg-rose-500/10 border border-rose-500/30 p-4 text-sm text-rose-200">
              {error}
            </div>
          )}

          {result ? (
            <>
              {/* Decision Hero Card */}
              <div
                className={`rounded-2xl border p-5 shadow-xl ${
                  result.decision === "ACCEPT"
                    ? "bg-emerald-950/35 border-emerald-500/35"
                    : result.decision === "REJECT"
                    ? "bg-rose-950/35 border-rose-500/35"
                    : "bg-amber-950/35 border-amber-500/35"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-3.5">
                    <div
                      className={`w-12 h-12 rounded-2xl flex items-center justify-center ${
                        result.decision === "ACCEPT"
                          ? "bg-emerald-500/20 text-emerald-400"
                          : result.decision === "REJECT"
                          ? "bg-rose-500/20 text-rose-400"
                          : "bg-amber-500/20 text-amber-400"
                      }`}
                    >
                      {result.decision === "ACCEPT" ? (
                        <ShieldCheck className="w-7 h-7" />
                      ) : (
                        <ShieldAlert className="w-7 h-7" />
                      )}
                    </div>
                    <div>
                      <div className="flex items-center gap-2.5">
                        <h2 className="text-xl font-bold tracking-tight text-white">
                          {result.decision === "ACCEPT"
                            ? "KABUL (Gerçek İmza)"
                            : result.decision === "REJECT"
                            ? "RET (Şüpheli / Sahte)"
                            : "İNCELEME GEREKLİ"}
                        </h2>
                        {isPredictionCorrect !== null && (
                          <span
                            className={`text-xs px-2.5 py-0.5 rounded-full font-medium ${
                              isPredictionCorrect
                                ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                                : "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                            }`}
                          >
                            {isPredictionCorrect ? "Doğru Tahmin ✓" : `Gerçek: ${result.ground_truth}`}
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-slate-300 mt-0.5">
                        Benzerlik Göstergesi: <strong>%{result.similarity_pct.toFixed(1)}</strong>
                        {result.ground_truth && (
                          <span className="text-slate-400"> • Veri Seti Etiketi: {result.ground_truth}</span>
                        )}
                      </p>
                    </div>
                  </div>

                  {/* Mini KPI Row */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 w-full sm:w-auto">
                    <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3 py-2">
                      <div className="text-[11px] text-slate-400">Kalibre Skor</div>
                      <div className="text-sm font-semibold text-white">{result.score.toFixed(3)}</div>
                    </div>
                    <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3 py-2">
                      <div className="text-[11px] text-slate-400">Eşik (≤ Kabul)</div>
                      <div className="text-sm font-semibold text-slate-200">{result.threshold.toFixed(3)}</div>
                    </div>
                    <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3 py-2">
                      <div className="text-[11px] text-slate-400">d_intra</div>
                      <div className="text-sm font-semibold text-slate-200">{result.d_intra.toFixed(3)}</div>
                    </div>
                    <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3 py-2">
                      <div className="text-[11px] text-slate-400">CPU Süresi</div>
                      <div className="text-sm font-semibold text-indigo-300">{Math.round(result.elapsed_ms)} ms</div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Interactive Forensic Viewer */}
              <div className="rounded-2xl bg-slate-900/80 border border-slate-800 overflow-hidden shadow-xl">
                {/* Tabs */}
                <div className="flex flex-wrap items-center justify-between border-b border-slate-800 px-4 pt-3 gap-2">
                  <div className="flex gap-1">
                    {(
                      [
                        ["heatmap", "Şüpheli Bölge Isı Haritası"],
                        ["alignment", "Vuruş Hizalama (Mavi/Kırmızı)"],
                        ["preprocess", "Ön İşleme & Referanslar"],
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        onClick={() => setActiveTab(id)}
                        className={`px-3.5 py-2 text-xs font-medium rounded-t-lg border-b-2 transition ${
                          activeTab === id
                            ? "border-indigo-500 text-white bg-slate-800/60"
                            : "border-transparent text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  {activeTab === "heatmap" && (
                    <div className="flex items-center gap-3 pb-2 text-xs text-slate-300">
                      <div className="flex items-center gap-1.5">
                        <Sliders className="w-3.5 h-3.5 text-slate-400" />
                        <span>Isı: %{heatmapOpacity}</span>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          value={heatmapOpacity}
                          onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                          className="w-20 accent-indigo-500"
                        />
                      </div>
                      <label className="flex items-center gap-1.5 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={showBoxes}
                          onChange={(e) => setShowBoxes(e.target.checked)}
                          className="accent-indigo-500"
                        />
                        <span>Kutular</span>
                      </label>
                    </div>
                  )}
                </div>

                <div className="p-5">
                  {activeTab === "heatmap" && (
                    <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
                      {/* Interactive Layered Canvas */}
                      <div className="xl:col-span-7 space-y-2.5">
                        <div className="relative rounded-xl overflow-hidden bg-white border border-slate-700 signature-stage aspect-[2/1] w-full">
                          <img
                            src={result.images.aligned_test_png}
                            alt="Hizalanmış test imzası"
                            className="w-full h-full object-contain block"
                          />
                          <img
                            src={result.images.heatmap_rgba_png}
                            alt="Şüpheli bölge ısı haritası"
                            style={{ opacity: heatmapOpacity / 100 }}
                            className="absolute inset-0 w-full h-full object-contain pointer-events-none transition-opacity"
                          />
                          {showBoxes && (
                            <svg
                              viewBox="0 0 256 128"
                              className="absolute inset-0 w-full h-full pointer-events-none"
                            >
                              {result.suspicious_regions.map((reg) => {
                                const isActive = hoveredRank === reg.rank;
                                const strokeColor =
                                  reg.severity >= 0.7 ? "#ef4444" : "#f97316";
                                return (
                                  <g key={reg.rank}>
                                    <rect
                                      x={reg.x}
                                      y={reg.y}
                                      width={reg.w}
                                      height={reg.h}
                                      fill={isActive ? `${strokeColor}26` : "none"}
                                      stroke={strokeColor}
                                      strokeWidth={isActive ? 2.5 : 1.5}
                                      rx={2}
                                    />
                                    <rect
                                      x={reg.x}
                                      y={Math.max(0, reg.y - 11)}
                                      width={16}
                                      height={11}
                                      fill={strokeColor}
                                      rx={2}
                                    />
                                    <text
                                      x={reg.x + 8}
                                      y={Math.max(8, reg.y - 2.5)}
                                      textAnchor="middle"
                                      fill="#ffffff"
                                      fontSize="7.5"
                                      fontWeight="700"
                                    >
                                      #{reg.rank}
                                    </text>
                                  </g>
                                );
                              })}
                            </svg>
                          )}
                        </div>
                        <p className="text-xs text-slate-400">{result.notes}</p>
                      </div>

                      {/* Suspicious Regions + Per-Ref Distances */}
                      <div className="xl:col-span-5 space-y-4">
                        <div>
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2.5 flex items-center gap-1.5">
                            <Layers className="w-3.5 h-3.5 text-indigo-400" />
                            Şüpheli / Tutarsız Bölgeler
                          </h3>
                          {result.suspicious_regions.length > 0 ? (
                            <div className="space-y-2">
                              {result.suspicious_regions.map((reg) => (
                                <div
                                  key={reg.rank}
                                  onMouseEnter={() => setHoveredRank(reg.rank)}
                                  onMouseLeave={() => setHoveredRank(null)}
                                  className={`p-3 rounded-xl border text-xs transition cursor-pointer ${
                                    hoveredRank === reg.rank
                                      ? "bg-rose-500/15 border-rose-500/50"
                                      : "bg-slate-950/70 border-slate-800 hover:border-slate-700"
                                  }`}
                                >
                                  <div className="flex items-center justify-between mb-1">
                                    <span className="font-semibold text-white">
                                      Bölge #{reg.rank} • {reg.location}
                                    </span>
                                    <span
                                      className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                                        reg.severity >= 0.7
                                          ? "bg-rose-500/20 text-rose-300"
                                          : "bg-amber-500/20 text-amber-300"
                                      }`}
                                    >
                                      Yoğunluk: {reg.severity.toFixed(2)}
                                    </span>
                                  </div>
                                  <p className="text-slate-400">
                                    Modelin layer3/layer4 özellik haritası bu bölgedeki vuruşu referanslarla tutarsız işaretledi.
                                  </p>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/25 text-xs text-emerald-300">
                              Belirgin bir bölgesel tutarsızlık yoğunlaşması tespit edilmedi.
                            </div>
                          )}
                        </div>

                        <div>
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2.5">
                            Her Referansla Mesafe Kırılımı
                          </h3>
                          <div className="space-y-2">
                            {result.per_ref_distances.map((item) => {
                              const pct = Math.min(100, Math.round((item.distance / 0.6) * 100));
                              return (
                                <div key={item.index} className="space-y-1">
                                  <div className="flex justify-between text-xs">
                                    <span className="text-slate-300 truncate max-w-[70%]">
                                      {item.label}
                                    </span>
                                    <span className="font-mono text-slate-400">
                                      {item.distance.toFixed(4)}
                                    </span>
                                  </div>
                                  <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                                    <div
                                      className="h-full rounded-full bg-indigo-500"
                                      style={{ width: `${pct}%` }}
                                    />
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  {activeTab === "alignment" && (
                    <div className="space-y-3">
                      <div className="rounded-xl overflow-hidden bg-white border border-slate-700 aspect-[2/1] max-w-2xl mx-auto">
                        <img
                          src={result.images.alignment_overlay_png}
                          alt="Hizalanmış vuruş karşılaştırması"
                          className="w-full h-full object-contain"
                        />
                      </div>
                      <div className="flex flex-wrap items-center justify-center gap-5 text-xs text-slate-300">
                        <span className="flex items-center gap-1.5">
                          <span className="w-3 h-3 rounded-sm bg-sky-500 inline-block" /> En Yakın Referans
                        </span>
                        <span className="flex items-center gap-1.5">
                          <span className="w-3 h-3 rounded-sm bg-rose-500 inline-block" /> Hizalanmış Test
                        </span>
                        <span className="flex items-center gap-1.5">
                          <span className="w-3 h-3 rounded-sm bg-slate-900 border border-slate-600 inline-block" /> Örtüşen Vuruşlar
                        </span>
                      </div>
                    </div>
                  )}

                  {activeTab === "preprocess" && (
                    <div className="space-y-4">
                      <p className="text-xs text-slate-400">
                        Tüm imzalar modele girmeden önce gölge giderme, Sauvola maskeleme, toz temizliği ve 128×256 oran-koruyan ortalama hattından geçirilir.
                      </p>
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                        {result.images.ref_preprocessed_pngs.map((src, idx) => (
                          <div key={idx} className="rounded-xl bg-slate-950 border border-slate-800 p-2 space-y-1.5">
                            <img src={src} alt={`Ref ${idx + 1}`} className="w-full rounded-lg bg-white" />
                            <div className="text-[11px] text-slate-400 text-center">
                              Referans #{idx + 1}
                            </div>
                          </div>
                        ))}
                        <div className="rounded-xl bg-indigo-950/30 border border-indigo-500/40 p-2 space-y-1.5">
                          <img
                            src={result.images.test_preprocessed_png}
                            alt="Test"
                            className="w-full rounded-lg bg-white"
                          />
                          <div className="text-[11px] text-indigo-300 font-medium text-center">
                            Test İmzası
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </>
          ) : (
            <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-12 text-center text-slate-400">
              {loading ? (
                <div className="flex flex-col items-center gap-3">
                  <Loader2 className="w-8 h-8 animate-spin text-indigo-400" />
                  <span className="text-sm">İmza analiz ediliyor...</span>
                </div>
              ) : (
                <p className="text-sm">Soldan bir örnek seçin veya kendi imzalarınızı yükleyip doğrulamayı başlatın.</p>
              )}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
