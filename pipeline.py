import hashlib
import html
import json
import logging
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests
from google import genai
from google.genai import types
from supabase import Client, create_client

# Konfigurasi Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("PolicyRadar")

# Konstanta Proyek
WIB = timezone(timedelta(hours=7))
PROJECT_START_DATE = datetime(2026, 12, 16, tzinfo=WIB)
LOOKBACK_DAYS = 6
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_MAX_RETRIES = 4
GEMINI_RETRY_DELAY_SECONDS = 15
GEMINI_BATCH_SIZE = 10
DASHBOARD_OUTPUT_PATH = "dashboard_data.json"
CORPUS_LIMIT = 150

POLICY_CLUSTERS = [
    {
        "name": "Ekonomi Digital & Teknologi",
        "query": "regulasi digital OR pajak digital OR kebocoran data OR aturan e-commerce OR kebijakan Komdigi",
    },
    {
        "name": "Fiskal, Ketenagakerjaan & Daya Beli",
        "query": "upah minimum OR kebijakan pajak OR subsidi BBM OR aturan outsourcing OR reformasi bansos",
    },
    {
        "name": "Kesehatan, Hukum & Layanan Publik",
        "query": "aturan BPJS Kesehatan OR jaminan kesehatan nasional OR pasal KUHP baru OR tarif transportasi publik",
    },
    {
        "name": "Energi, Pertambangan & Lingkungan",
        "query": "izin tambang OR kebijakan hilirisasi OR regulasi lingkungan OR polusi udara OR transisi energi",
    },
    {
        "name": "Pendidikan, Riset & Anggaran",
        "query": "anggaran pendidikan OR aturan UKT OR kebijakan Kemendikdasmen OR tunjangan guru OR revitalisasi sekolah",
    },
]

SPAM_LINK_PATTERN = re.compile(
    r"(https?://|www\.|bit\.ly|t\.me|tinyurl\.com|wa\.me|\b[a-z0-9-]+\.(com|id|net|org|xyz|info|co\.id)/)",
    re.IGNORECASE,
)


def get_env_var(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise EnvironmentError(f"Environment variable '{name}' belum diatur.")
    return value


def compute_cycle_id(now_wib: datetime) -> str:
    """Menghitung cycle_id berbasis kelipatan 6 hari sejak 2026-12-16."""
    start_day = PROJECT_START_DATE.date()
    current_day = now_wib.date()
    delta_days = (current_day - start_day).days
    if delta_days < 0:
        delta_days = 0
    cycle_number = (delta_days // 6) + 1
    return f"2026-C{cycle_number:02d}"


def compute_item_hash(raw_text: str) -> str:
    normalized = raw_text.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def is_valid_comment(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    if SPAM_LINK_PATTERN.search(cleaned):
        return False
    words = [w for w in re.split(r"\s+", cleaned) if w]
    if len(words) < 4:
        return False
    return True


def fetch_google_news_media(
    cluster_name: str, query: str, cutoff_utc: datetime, max_items: int = 10
) -> list[dict[str, Any]]:
    """Menarik hingga 10 judul berita terbaru (maks 6 hari terakhir) dari Google News RSS Indonesia."""
    results: list[dict[str, Any]] = []
    rss_query = f"({query}) when:{LOOKBACK_DAYS}d"
    encoded_q = urllib.parse.quote(rss_query)
    url = f"https://news.google.com/rss/search?q={encoded_q}&hl=id&gl=ID&ceid=ID:id"

    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        items = root.findall("./channel/item")

        for item in items:
            if len(results) >= max_items:
                break

            title_el = item.find("title")
            link_el = item.find("link")
            pub_date_el = item.find("pubDate")
            source_el = item.find("source")

            raw_title = (
                html.unescape(title_el.text.strip())
                if title_el is not None and title_el.text
                else ""
            )
            if not raw_title:
                continue

            published_dt = datetime.now(timezone.utc)
            if pub_date_el is not None and pub_date_el.text:
                try:
                    parsed_dt = parsedate_to_datetime(pub_date_el.text.strip())
                    if parsed_dt.tzinfo is None:
                        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
                    published_dt = parsed_dt.astimezone(timezone.utc)
                except (TypeError, ValueError):
                    pass

            if published_dt < cutoff_utc:
                continue

            source_name = (
                source_el.text.strip()
                if source_el is not None and source_el.text
                else "Google News Indonesia"
            )
            source_url = link_el.text.strip() if link_el is not None and link_el.text else ""

            results.append(
                {
                    "cluster": cluster_name,
                    "source_type": "Media",
                    "source_name": source_name,
                    "source_url": source_url,
                    "raw_text": raw_title,
                    "published_at": published_dt.isoformat(),
                }
            )

        logger.info("[Media][%s] Berhasil menarik %d artikel.", cluster_name, len(results))
    except Exception as exc:
        logger.error("[Media][%s] Gagal menarik Google News RSS: %s", cluster_name, exc)
    finally:
        time.sleep(2)

    return results


def fetch_youtube_public_comments(
    cluster_name: str,
    query: str,
    youtube_api_key: str,
    cutoff_utc: datetime,
    max_videos: int = 2,
    max_comments_per_video: int = 5,
) -> list[dict[str, Any]]:
    """Mencari 2 video berita teratas (6 hari terakhir) dan menarik maks 5 komentar per video."""
    results: list[dict[str, Any]] = []
    search_url = "https://www.googleapis.com/youtube/v3/search"
    comments_url = "https://www.googleapis.com/youtube/v3/commentThreads"

    published_after = cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    search_params = {
        "part": "snippet",
        "q": f"berita {query}",
        "type": "video",
        "videoDuration": "medium",
        "regionCode": "ID",
        "relevanceLanguage": "id",
        "publishedAfter": published_after,
        "order": "relevance",
        "maxResults": max_videos,
        "key": youtube_api_key,
    }

    videos: list[dict[str, str]] = []
    try:
        search_resp = requests.get(search_url, params=search_params, timeout=20)
        search_resp.raise_for_status()
        search_data = search_resp.json()

        for item in search_data.get("items", []):
            video_id = item.get("id", {}).get("videoId")
            snippet = item.get("snippet", {})
            if video_id:
                videos.append(
                    {
                        "video_id": video_id,
                        "channel_title": snippet.get("channelTitle", "YouTube"),
                        "video_title": html.unescape(snippet.get("title", "")),
                    }
                )
        logger.info("[Public][%s] Ditemukan %d video YouTube.", cluster_name, len(videos))
    except Exception as exc:
        logger.error("[Public][%s] Gagal mencari video YouTube: %s", cluster_name, exc)
        time.sleep(2)
        return results

    time.sleep(2)

    for video in videos:
        video_id = video["video_id"]
        comment_params = {
            "part": "snippet",
            "videoId": video_id,
            "order": "relevance",
            "textFormat": "plainText",
            "maxResults": 20,
            "key": youtube_api_key,
        }
        collected_for_video = 0
        try:
            comm_resp = requests.get(comments_url, params=comment_params, timeout=20)
            if comm_resp.status_code == 403:
                logger.warning(
                    "[Public][%s] Komentar dinonaktifkan/terbatas pada video %s.",
                    cluster_name,
                    video_id,
                )
                time.sleep(2)
                continue

            comm_resp.raise_for_status()
            comm_data = comm_resp.json()

            for thread in comm_data.get("items", []):
                if collected_for_video >= max_comments_per_video:
                    break

                top_comment = (
                    thread.get("snippet", {})
                    .get("topLevelComment", {})
                    .get("snippet", {})
                )
                raw_comment = html.unescape(top_comment.get("textDisplay", "")).strip()
                raw_comment = re.sub(r"\s+", " ", raw_comment)

                if not is_valid_comment(raw_comment):
                    continue

                published_at = top_comment.get("publishedAt") or datetime.now(timezone.utc).isoformat()
                results.append(
                    {
                        "cluster": cluster_name,
                        "source_type": "Public",
                        "source_name": f"{video['channel_title']} ({video_id})",
                        "source_url": f"https://www.youtube.com/watch?v={video_id}",
                        "raw_text": raw_comment,
                        "published_at": published_at,
                    }
                )
                collected_for_video += 1

            logger.info(
                "[Public][%s] Video %s: %d komentar valid diambil.",
                cluster_name,
                video_id,
                collected_for_video,
            )
        except Exception as exc:
            logger.error(
                "[Public][%s] Gagal menarik komentar video %s: %s",
                cluster_name,
                video_id,
                exc,
            )
        finally:
            time.sleep(2)

    return results


def build_gemini_response_schema() -> types.Schema:
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "items": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "index": types.Schema(type=types.Type.INTEGER),
                        "sentiment": types.Schema(
                            type=types.Type.STRING,
                            enum=["Positif", "Netral", "Negatif"],
                        ),
                        "sentiment_score": types.Schema(type=types.Type.NUMBER),
                        "narrative_frame": types.Schema(
                            type=types.Type.STRING,
                            enum=[
                                "Beban Ekonomi",
                                "Kepastian Hukum",
                                "Kritik Implementasi",
                                "Dukungan Inovasi",
                                "Informasi Umum",
                            ],
                        ),
                        "urgency_level": types.Schema(
                            type=types.Type.STRING,
                            enum=["Rendah", "Sedang", "Tinggi"],
                        ),
                    },
                    required=[
                        "index",
                        "sentiment",
                        "sentiment_score",
                        "narrative_frame",
                        "urgency_level",
                    ],
                ),
            )
        },
        required=["items"],
    )


def is_retryable_gemini_error(exc: Exception) -> bool:
    """Mendeteksi error 503 UNAVAILABLE atau 429 dari Gemini API."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in (429, 503):
        return True
    err_text = str(exc).upper()
    return any(
        marker in err_text
        for marker in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED")
    )


def generate_with_retry(
    client: genai.Client,
    model_name: str,
    prompt: str,
    schema: types.Schema,
    max_retries: int = GEMINI_MAX_RETRIES,
    retry_delay: int = GEMINI_RETRY_DELAY_SECONDS,
) -> dict[str, Any] | None:
    """Memanggil Gemini API dengan retry otomatis (jeda 15 detik) pada error 503/429."""
    total_attempts = 1 + max_retries
    for attempt in range(1, total_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.1,
                ),
            )
            return json.loads(response.text)
        except Exception as exc:
            retryable = is_retryable_gemini_error(exc)
            if retryable and attempt < total_attempts:
                logger.warning(
                    "Model %s mengembalikan error sementara (%s). Menunggu %d detik lalu mencoba ulang (%d/%d)...",
                    model_name,
                    exc,
                    retry_delay,
                    attempt,
                    max_retries,
                )
                time.sleep(retry_delay)
                continue

            logger.error(
                "Model %s gagal pada percobaan %d/%d: %s",
                model_name,
                attempt,
                total_attempts,
                exc,
            )
            return None
    return None


def find_alternative_gemini_models(client: genai.Client) -> list[str]:
    """Mencari model alternatif secara dinamis lewat client.models.list() yang mengandung 'flash' atau 'hydrogen'."""
    candidates: list[str] = []
    try:
        for model in client.models.list():
            raw_name = getattr(model, "name", "") or ""
            clean_name = raw_name.removeprefix("models/").strip()
            lower_name = clean_name.lower()

            if not clean_name or clean_name == GEMINI_MODEL:
                continue
            if "flash" not in lower_name and "hydrogen" not in lower_name:
                continue

            supported_actions = getattr(model, "supported_actions", None)
            if supported_actions and "generateContent" not in supported_actions:
                continue

            # Hindari model non-teks (tts/image/audio-only) jika ada
            if any(skip in lower_name for skip in ("tts", "image", "native-audio", "live")):
                continue

            candidates.append(clean_name)
    except Exception as exc:
        logger.error("Gagal mengambil daftar model dinamis via client.models.list(): %s", exc)

    logger.info("Kandidat model alternatif ditemukan: %s", candidates)
    return candidates


def classify_batch_with_gemini(
    client: genai.Client, batch_items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Mengklasifikasikan maksimal 10 teks sekaligus menggunakan Gemini Structured Output."""
    schema = build_gemini_response_schema()

    payload_lines = []
    for idx, item in enumerate(batch_items):
        payload_lines.append(
            f"[{idx}] (Klaster: {item['cluster']} | Sumber: {item['source_type']}) {item['raw_text']}"
        )

    prompt = (
        "Anda adalah analis kebijakan publik Indonesia senior. "
        "Klasifikasikan setiap item teks berikut sesuai skema JSON yang ditentukan.\n\n"
        "Panduan:\n"
        "- sentiment: 'Positif', 'Netral', atau 'Negatif'\n"
        "- sentiment_score: angka float antara -1.00 (sangat negatif) sampai 1.00 (sangat positif)\n"
        "- narrative_frame: pilih salah satu dari "
        "['Beban Ekonomi', 'Kepastian Hukum', 'Kritik Implementasi', 'Dukungan Inovasi', 'Informasi Umum']\n"
        "- urgency_level: 'Rendah', 'Sedang', atau 'Tinggi' berdasarkan dampak regulasi & eskalasi isu publik\n"
        "- Pastikan field 'index' cocok dengan nomor [index] pada daftar.\n\n"
        "Daftar Teks:\n" + "\n".join(payload_lines)
    )

    fallback_map = {
        idx: {
            "sentiment": "Netral",
            "sentiment_score": 0.0,
            "narrative_frame": "Informasi Umum",
            "urgency_level": "Rendah",
        }
        for idx in range(len(batch_items))
    }

    try:
        parsed = generate_with_retry(
            client,
            GEMINI_MODEL,
            prompt,
            schema,
            max_retries=GEMINI_MAX_RETRIES,
            retry_delay=GEMINI_RETRY_DELAY_SECONDS,
        )

        if parsed is None:
            logger.warning(
                "Model utama %s gagal setelah %d kali retry. Mencari model alternatif via client.models.list()...",
                GEMINI_MODEL,
                GEMINI_MAX_RETRIES,
            )
            alternative_models = find_alternative_gemini_models(client)
            for alt_model in alternative_models:
                logger.info("Mencoba model alternatif dinamis: %s", alt_model)
                parsed = generate_with_retry(
                    client,
                    alt_model,
                    prompt,
                    schema,
                    max_retries=1,
                    retry_delay=GEMINI_RETRY_DELAY_SECONDS,
                )
                if parsed is not None:
                    logger.info("Batch berhasil diproses menggunakan model alternatif: %s", alt_model)
                    break

        if parsed is not None:
            classified_items = parsed.get("items", [])
            for entry in classified_items:
                idx = entry.get("index")
                if isinstance(idx, int) and 0 <= idx < len(batch_items):
                    score = float(entry.get("sentiment_score", 0.0))
                    score = round(max(-1.0, min(1.0, score)), 2)
                    fallback_map[idx] = {
                        "sentiment": entry.get("sentiment", "Netral"),
                        "sentiment_score": score,
                        "narrative_frame": entry.get("narrative_frame", "Informasi Umum"),
                        "urgency_level": entry.get("urgency_level", "Rendah"),
                    }
        else:
            logger.error(
                "Model utama (%s) dan seluruh model alternatif gagal memproses batch. Menggunakan label default.",
                GEMINI_MODEL,
            )
    except Exception as exc:
        logger.error("Kesalahan tak terduga saat memproses batch Gemini API: %s", exc)
    finally:
        time.sleep(2)

    enriched: list[dict[str, Any]] = []
    for idx, item in enumerate(batch_items):
        labels = fallback_map[idx]
        enriched.append({**item, **labels})
    return enriched


def upsert_records_to_supabase(supabase: Client, records: list[dict[str, Any]]) -> None:
    if not records:
        logger.info("Tidak ada record baru untuk disimpan ke Supabase.")
        return

    chunk_size = 50
    for i in range(0, len(records), chunk_size):
        chunk = records[i : i + chunk_size]
        try:
            supabase.table("policy_records").upsert(
                chunk,
                on_conflict="item_hash",
                ignore_duplicates=True,
            ).execute()
            logger.info("Upsert %d record ke Supabase berhasil.", len(chunk))
        except Exception as exc:
            logger.error("Gagal upsert batch ke Supabase: %s", exc)
        finally:
            time.sleep(2)


def fetch_all_policy_records(supabase: Client) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    page_size = 1000
    offset = 0

    while True:
        try:
            response = (
                supabase.table("policy_records")
                .select("*")
                .order("published_at", desc=True)
                .range(offset, offset + page_size - 1)
                .execute()
            )
            batch = response.data or []
            all_rows.extend(batch)
            if len(batch) < page_size:
                break
            offset += page_size
            time.sleep(1)
        except Exception as exc:
            logger.error("Gagal menarik data dari Supabase pada offset %d: %s", offset, exc)
            break

    logger.info("Total korpus ditarik dari Supabase: %d baris.", len(all_rows))
    return all_rows


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {
            "total_records": 0,
            "avg_sentiment_score": 0.0,
            "sentiment_distribution": {},
            "source_distribution": {},
            "narrative_frame_distribution": {},
            "urgency_distribution": {},
        }

    scores = [float(r.get("sentiment_score") or 0.0) for r in rows]
    sentiment_counts = Counter(r.get("sentiment", "Netral") for r in rows)
    source_counts = Counter(r.get("source_type", "Media") for r in rows)
    frame_counts = Counter(r.get("narrative_frame", "Informasi Umum") for r in rows)
    urgency_counts = Counter(r.get("urgency_level", "Rendah") for r in rows)

    return {
        "total_records": total,
        "avg_sentiment_score": round(sum(scores) / total, 4),
        "sentiment_distribution": dict(sentiment_counts),
        "source_distribution": dict(source_counts),
        "narrative_frame_distribution": dict(frame_counts),
        "urgency_distribution": dict(urgency_counts),
    }


def build_and_export_dashboard_data(
    all_rows: list[dict[str, Any]], current_cycle_id: str, generated_at: datetime
) -> None:
    by_cycle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cycle_cluster: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for row in all_rows:
        cyc = row.get("cycle_id", "UNKNOWN")
        clu = row.get("cluster", "UNKNOWN")
        by_cycle[cyc].append(row)
        by_cluster[clu].append(row)
        by_cycle_cluster[cyc][clu].append(row)

    cycle_summary = {
        cyc: {
            **summarize_group(rows),
            "clusters": {
                clu: summarize_group(clu_rows)
                for clu, clu_rows in sorted(by_cycle_cluster[cyc].items())
            },
        }
        for cyc, rows in sorted(by_cycle.items())
    }

    cluster_summary = {
        clu: summarize_group(rows) for clu, rows in sorted(by_cluster.items())
    }

    sorted_rows = sorted(
        all_rows,
        key=lambda r: (r.get("published_at") or "", r.get("created_at") or ""),
        reverse=True,
    )

    dashboard_payload = {
        "metadata": {
            "system_name": "Public Policy & Regulatory Impact Radar",
            "current_cycle_id": current_cycle_id,
            "generated_at_wib": generated_at.isoformat(),
            "total_corpus_count": len(all_rows),
            "exported_corpus_count": min(CORPUS_LIMIT, len(sorted_rows)),
        },
        "overall_summary": summarize_group(all_rows),
        "metrics_by_cycle": cycle_summary,
        "metrics_by_cluster": cluster_summary,
        "latest_corpus": sorted_rows[:CORPUS_LIMIT],
    }

    with open(DASHBOARD_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, ensure_ascii=False, indent=2)

    logger.info(
        "Berhasil mengekspor ringkasan metrik dan %d korpus terbaru ke '%s'.",
        len(dashboard_payload["latest_corpus"]),
        DASHBOARD_OUTPUT_PATH,
    )


def main() -> None:
    gemini_api_key = get_env_var("GEMINI_API_KEY")
    youtube_api_key = get_env_var("YOUTUBE_API_KEY")
    supabase_url = get_env_var("SUPABASE_URL")
    supabase_key = get_env_var("SUPABASE_KEY")

    now_wib = datetime.now(WIB)
    cutoff_utc = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)
    cycle_id = compute_cycle_id(now_wib)
    logger.info("Memulai pipeline siklus %s pada %s", cycle_id, now_wib.isoformat())

    # 1. Pengumpulan data Media & Public per klaster
    raw_collected: list[dict[str, Any]] = []
    seen_hashes_in_run: set[str] = set()

    for cluster in POLICY_CLUSTERS:
        cluster_name = cluster["name"]
        query = cluster["query"]

        media_items = fetch_google_news_media(cluster_name, query, cutoff_utc, max_items=10)
        public_items = fetch_youtube_public_comments(
            cluster_name,
            query,
            youtube_api_key,
            cutoff_utc,
            max_videos=2,
            max_comments_per_video=5,
        )

        for item in media_items + public_items:
            item_hash = compute_item_hash(item["raw_text"])
            if item_hash in seen_hashes_in_run:
                continue
            seen_hashes_in_run.add(item_hash)
            item["item_hash"] = item_hash
            item["cycle_id"] = cycle_id
            raw_collected.append(item)

    logger.info("Total item unik terkumpul pada siklus ini: %d", len(raw_collected))

    # 2. Klasifikasi batch (10 teks/request) menggunakan Gemini API
    gemini_client = genai.Client(api_key=gemini_api_key)
    enriched_records: list[dict[str, Any]] = []

    for i in range(0, len(raw_collected), GEMINI_BATCH_SIZE):
        batch = raw_collected[i : i + GEMINI_BATCH_SIZE]
        logger.info(
            "Mengklasifikasikan batch %d-%d dari %d item...",
            i + 1,
            i + len(batch),
            len(raw_collected),
        )
        classified_batch = classify_batch_with_gemini(gemini_client, batch)
        enriched_records.extend(classified_batch)

    # 3. Simpan ke Supabase (upsert dengan ignore_duplicates=True)
    supabase: Client = create_client(supabase_url, supabase_key)
    upsert_records_to_supabase(supabase, enriched_records)

    # 4. Tarik seluruh korpus & ekspor agregasi + 150 korpus terbaru ke dashboard_data.json
    all_rows = fetch_all_policy_records(supabase)
    build_and_export_dashboard_data(all_rows, cycle_id, now_wib)
    logger.info("Pipeline selesai dengan sukses.")


if __name__ == "__main__":
    main()
