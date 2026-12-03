// ─── LLM Models ────────────────────────────────────────────────────────────────

export interface Model {
  id: string;
  provider: "google_genai" | "openai" | "anthropic";
  display_name: string;
  max_context: number;
  thinking_capable: boolean;
  default: boolean;
}

export interface ModelsResponse {
  models: Model[];
}

export interface EnvKeysResponse {
  google: boolean;
  openai: boolean;
  anthropic: boolean;
  sec_header: boolean;
  tavily: boolean;
  free_trial_model_id: string | null;
  free_trial_queries: number;
  /** Model ids the operator's server keys cover for this caller. */
  operator_models?: string[];
}

/** `GET /usage`: how much of the operator-paid allowance the caller has left. */
export interface UsageResponse {
  signed_in: boolean;
  units_used: number | null;
  units_limit: number | null;
  units_remaining: number | null;
  /** The operator-wide daily pool is spent, for everyone. */
  global_exhausted: boolean;
  approx_questions_remaining: number | null;
  trial_queries_remaining: number | null;
  trial_queries_limit: number | null;
}

// ─── API Keys ──────────────────────────────────────────────────────────────────

export interface ApiKeys {
  google_api_key: string;
  openai_api_key: string;
  anthropic_api_key: string;
  tavily_api_key: string;
  model_id: string;
}

// ─── Sessions ──────────────────────────────────────────────────────────────────

export interface Session {
  id: string;
  ticker: string;
  model: string | null;
  created_at: string;
}

export interface TickerSummary {
  ticker: string;
  session_count: number;
  last_active: string;
}

export interface Message {
  id?: string;
  role: "user" | "assistant";
  content: string;
  created_at?: string;
}

// ─── Stock / Chart ─────────────────────────────────────────────────────────────

export interface Candle {
  time: string | number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface Pattern {
  type: string;
  direction: "bullish" | "bearish";
  confidence: number;
  time?: string | number;
  status?: string;
}

export interface ChartResponse {
  candles: Candle[];
  indicators: Record<string, unknown>;
  quote: { price: number; currency: string };
  patterns: Pattern[];
}

export interface Quote {
  price: number;
  previousClose: number;
  change: number;
  changePercent: number;
}

export interface QuotesResponse {
  quotes: Record<string, Quote>;
}

// ─── Company Profile ───────────────────────────────────────────────────────────

export interface CompanyInfo {
  name: string;
  sector: string;
  industry: string;
  country: string;
  website: string;
  summary: string;
  employees: number;
}

export interface Metrics {
  market_cap: number;
  pe_ratio: number;
  forward_pe: number;
  price_to_book: number;
  "52wk_high": number;
  "52wk_low": number;
  dividend_yield: number;
  beta: number;
}

/** `technicals` in GET /company/{ticker}/profile. Each block is `{}` when the
 *  indicator couldn't be computed (e.g. too little price history). */
export interface Technicals {
  rsi?: { current?: number; signal?: string };
  macd?: {
    macd_line?: number;
    signal_line?: number;
    histogram?: number;
    signal?: string;
  };
  adx?: {
    adx?: number;
    plus_di?: number;
    minus_di?: number;
    trend_strength?: string;
    signal?: string;
  };
  bollinger_bands?: {
    upper_band?: number;
    middle_band?: number;
    lower_band?: number;
    position?: string;
    width?: number;
  };
  moving_averages?: Record<string, number>;
  volatility?: Record<string, unknown>;
}

/** `regime` in GET /company/{ticker}/profile; `{}` when detection failed. */
export interface MarketRegime {
  trend?: string;
  volatility?: string;
  phase?: string;
  recommendations?: string[];
}

export interface CompanyProfileResponse {
  ticker: string;
  company: CompanyInfo;
  metrics: Metrics;
  quote: Quote;
  earnings: {
    earnings_date?: string;
    earnings_average?: number;
    earnings_high?: number;
    earnings_low?: number;
    revenue_average?: number;
  } | null;
  technicals: Technicals;
  patterns: Pattern[];
  regime: MarketRegime;
}

// ─── Filings ───────────────────────────────────────────────────────────────────

export interface FilingMetadata {
  cik: string;
  accession: string;
  filing_date: string;
  period_of_report: string;
  edgar_url: string;
  form_type?: string;
}

export interface FilingAnalysis {
  [key: string]: unknown;
}

export interface FilingsResponse {
  ticker: string;
  tenk?: {
    metadata: FilingMetadata;
    // Original sections
    risk_10k?: FilingAnalysis;
    mda_10k?: FilingAnalysis;
    balance?: FilingAnalysis;
    // Newly surfaced 10-K sections
    business?: FilingAnalysis;
    cybersecurity?: FilingAnalysis;
    legal?: FilingAnalysis;
    market_risk?: FilingAnalysis;
    // XBRL financial statements
    income_stmt?: FilingAnalysis;
    cashflow?: FilingAnalysis;
  };
  tenq?: {
    metadata: FilingMetadata;
    risk_10q?: FilingAnalysis;
    mda_10q?: FilingAnalysis;
  };
  eightk?: {
    kind: "earnings" | "event" | "none";
    metadata?: FilingMetadata;
    analysis?: FilingAnalysis;
    reason?: string;
  };
}

// ─── Watchlist ─────────────────────────────────────────────────────────────────

export interface WatchlistItem {
  ticker: string;
  added_at: string;
  name: string | null;
  sector: string | null;
}

export interface WatchlistResponse {
  tickers: WatchlistItem[];
}

export interface BriefingResponse {
  briefing: string;
  thinking?: string;
  structured?: Record<string, unknown>;
  tickers: string[];
}

// ─── Filing SSE Stream ─────────────────────────────────────────────────────────

export interface FilingProgressEvent {
  type: "progress";
  step: string; // "edgar_fetch" | "10-K/risk_10k" | ...
  status:
    | "fetching"
    | "complete"
    | "processing"
    | "cached"
    | "done"
    | "failed"
    | "needs_key"
    | "budget_exceeded";
  duration?: number;
  message?: string;
}

export interface FilingMetadataEvent {
  type: "metadata";
  tenk_metadata: FilingMetadata | null;
  tenq_metadata: FilingMetadata | null;
  eightk_kind: "earnings" | "event" | "none";
  eightk_metadata: FilingMetadata | null;
}

export interface FilingSectionEvent {
  type: "section";
  form: string; // "10-K" | "10-Q" | "8-K"
  key: string;  // "risk_10k" | "mda_10k" | "balance" | "risk_10q" | "mda_10q" | "earnings" | "event"
  data: FilingAnalysis;
}

export interface FilingCompleteEvent {
  type: "complete";
}

export interface FilingErrorEvent {
  type: "error";
  message: string;
}

export type FilingStreamEvent =
  | FilingProgressEvent
  | FilingMetadataEvent
  | FilingSectionEvent
  | FilingCompleteEvent
  | FilingErrorEvent;

// ─── WebSocket Messages ────────────────────────────────────────────────────────

export type WsMessageType =
  | "auth_success"
  | "system"
  | "node"
  | "tool"
  | "thinking"
  | "token"
  | "response"
  | "figure_checks"
  | "error";

/** One dollar figure in an answer the server checked against the filing's XBRL
 *  statements. `start`/`end` are offsets into the answer's markdown source. */
export interface FigureCheck {
  text: string;
  start: number;
  end: number;
  status: "verified" | "mismatch";
  concept: string;
  label: string;
  fiscal_period: string;
  filing_value: number;
  form: string;
  accession: string;
}

export interface WsMessage {
  type: WsMessageType;
  message?: string;
  session_id?: string;
  resumed?: boolean;
  model_id?: string;
  tool?: string;
  step?: number;
  total?: number;
  free_trial?: boolean;
  free_trial_queries?: number | null;
  /** `figure_checks` frames: unvalidated until parseFigureChecks. */
  checks?: unknown;
}

// ─── UI State ──────────────────────────────────────────────────────────────────

export interface StreamingMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  thinking?: string;
  isStreaming?: boolean;
  status?: string;
  figureChecks?: FigureCheck[];
}
