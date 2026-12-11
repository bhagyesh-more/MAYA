let activeAudio: HTMLAudioElement | null = null;

export function stopSpeaking(): void {
  if (activeAudio) {
    activeAudio.pause();
    activeAudio = null;
  }
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
}

export function speakTextOrAudio(
  text: string,
  language: string,
  audioBase64?: string | null,
  mimeType = "audio/wav"
): void {
  stopSpeaking();
  if (audioBase64) {
    const src = `data:${mimeType};base64,${audioBase64}`;
    activeAudio = new Audio(src);
    void activeAudio.play().catch(() => {
      speakViaBrowser(text, language);
    });
    return;
  }
  speakViaBrowser(text, language);
}

function speakViaBrowser(text: string, language: string): void {
  if (!("speechSynthesis" in window) || !text) return;
  const utter = new SpeechSynthesisUtterance(text);
  const langMap: Record<string, string> = { en: "en-US", hi: "hi-IN", mr: "mr-IN" };
  utter.lang = langMap[language] || "en-US";
  window.speechSynthesis.speak(utter);
}

export function supportsBrowserSpeechRecognition(): boolean {
  return "SpeechRecognition" in window || "webkitSpeechRecognition" in window;
}

export function recognizeOnceViaBrowser(
  language: string,
  onResult: (transcript: string) => void,
  onError: (message: string) => void
): () => void {
  const win = window as unknown as {
    SpeechRecognition?: new () => SpeechRecognitionInstance;
    webkitSpeechRecognition?: new () => SpeechRecognitionInstance;
  };
  const RecCtor = win.SpeechRecognition || win.webkitSpeechRecognition;
  if (!RecCtor) {
    onError("Browser SpeechRecognition unavailable; recording audio fallback or type your message.");
    return () => {};
  }
  const rec = new RecCtor();
  const langMap: Record<string, string> = { en: "en-US", hi: "hi-IN", mr: "mr-IN" };
  rec.lang = langMap[language] || "en-US";
  rec.interimResults = false;
  rec.maxAlternatives = 1;
  rec.onresult = (ev) => {
    const transcript = ev.results?.[0]?.[0]?.transcript || "";
    if (transcript) onResult(transcript);
  };
  rec.onerror = (ev) => onError(ev.error || "Speech recognition error");
  rec.start();
  return () => rec.stop();
}

interface SpeechRecognitionInstance {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
  start(): void;
  stop(): void;
}
