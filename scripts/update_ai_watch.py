import gzip
import json
import re
import sys
import subprocess
import xml.etree.ElementTree as ET
from html import unescape
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / 'data' / 'ai_watch.json'
TRANSLATIONS_PATH = Path(__file__).resolve().parents[1] / 'data' / 'ai_watch_translations.json'
TRANSLATION_CACHE_PATH = Path(__file__).resolve().parents[1] / 'data' / 'ai_watch_translation_cache.json'
SOURCES = {
    'openai': ('OpenAI', 'https://openai.com/zh-Hans-CN/news/rss.xml'),
    'deepmind': ('Google DeepMind', 'https://deepmind.google/blog/rss.xml'),
    'anthropic': ('Anthropic', 'https://www.anthropic.com/research'),
    'qwen': ('Qwen', 'https://qwen.ai/research/rss?language=zh-CN'),
    'microsoft': ('Microsoft Research', 'https://www.microsoft.com/en-us/research/blog/feed/'),
    'deepseek': ('DeepSeek', 'https://api-docs.deepseek.com/zh-cn/updates/'),
    'prodclub': ('ProdClub AI 雷达', 'https://prodclub.ai/radar/feed.xml'),
}

class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
    def handle_data(self, data):
        self.parts.append(data)

def clean_html(value):
    parser = TextExtractor()
    parser.feed(value or '')
    return re.sub(r'\s+', ' ', ' '.join(parser.parts)).strip()

def read_feed(url):
    result = subprocess.run(
        ['curl', '-fsSL', '--max-time', '45', '-A', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36', url],
        check=True, capture_output=True,
    )
    content = result.stdout
    if content.startswith(b'\x1f\x8b'):
        content = gzip.decompress(content)
    return ET.fromstring(content).findall('./channel/item')

def read_anthropic(url):
    result = subprocess.run(
        ['curl', '-fsSL', '--max-time', '45', '-A', 'Mozilla/5.0', url],
        check=True, capture_output=True,
    )
    content = result.stdout
    if content.startswith(b'\x1f\x8b'):
        content = gzip.decompress(content)
    html = content.decode('utf-8')
    articles = re.findall(r'<article\b[^>]*data-listing-row[^>]*>.*?</article>', html, re.I | re.S)
    records = []
    for article in articles:
        date_match = re.search(r'<time[^>]*>(.*?)</time>', article, re.I | re.S)
        title_match = re.search(r'<h[23][^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', article, re.I | re.S)
        if not date_match or not title_match:
            continue
        path, title = title_match.groups()
        if not path.startswith(('/research/', '/institute/')):
            continue
        date = datetime.strptime(clean_html(date_match.group(1)), '%b %d, %Y').replace(tzinfo=timezone.utc)
        description = re.search(r'<p[^>]*metaDescription[^>]*>(.*?)</p>', article, re.I | re.S)
        records.append({'title': clean_html(title), 'url': 'https://www.anthropic.com' + path,
                        'date': date.isoformat(), 'source': 'Anthropic',
                        'summary': clean_html(description.group(1)) if description else '',
                        'person': '', 'tags': []})
    if not records:
        raise ValueError('无法从 Anthropic 研究页面提取文章')
    return records

def read_deepseek(url):
    def strip_tags(value):
        return unescape(re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', value or ''))).replace('\u200b', '').replace('\u2060', '').strip()

    html = subprocess.run(
        ['curl', '-fsSL', '--compressed', '--max-time', '45', '-A',
         'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36', url],
        check=True, capture_output=True,
    ).stdout.decode('utf-8')
    records = []
    # The Chinese update log is a single official page with dated headings and release notes.
    body_start = html.find('<div class="theme-doc-markdown markdown">')
    body = html[body_start:] if body_start >= 0 else html
    slug_by_date = {}
    for anchor, date_text in re.findall(
        r'<h2[^>]+id="([^"]+)"[^>]*>(.*?)</h2>', body, re.I | re.S
    ):
        date_match = re.search(r'时间[:：]\s*(\d{4}-\d{2}-\d{2})', strip_tags(date_text))
        if date_match:
            slug_by_date.setdefault(date_match.group(1), anchor)
    sections = re.split(r'(?=<h2[^>]*>(?:(?!</h2>).)*?时间[:：])', body, flags=re.S)[1:]
    for section in sections:
        date_match = re.search(r'<h2[^>]*>.*?时间[:：]\s*(\d{4}-\d{2}-\d{2}).*?</h2>', section, re.I | re.S)
        if not date_match:
            continue
        date = datetime.strptime(date_match.group(1), '%Y-%m-%d').replace(tzinfo=timezone.utc)
        title_match = re.search(r'<h3[^>]*>(.*?)</h3>', section, re.I | re.S)
        title = strip_tags(title_match.group(1)) if title_match else ''
        if not title:
            continue
        after_title = section[title_match.end():]
        first_block = re.search(r'<(p|ul|ol)[^>]*>(.*?)</\1>', after_title, re.I | re.S)
        summary = strip_tags(first_block.group(2)) if first_block else ''
        anchor = slug_by_date.get(date.strftime('%Y-%m-%d'), date.strftime('%Y-%m-%d'))
        link = url + '#' + anchor
        records.append({
            'title': f'{title}｜{date.strftime("%Y-%m-%d")}', 'url': link,
            'date': date.isoformat(), 'source': 'DeepSeek',
            'summary': summary[:420].rstrip() + ('…' if len(summary) > 420 else ''),
            'person': '', 'tags': ['更新日志'],
        })
    if not records:
        raise ValueError('无法从 DeepSeek 官方中文更新日志提取文章')
    return records

def entry(item, source, kind):
    url = (item.findtext('link') or '').strip()
    title = clean_html(item.findtext('title'))
    date = parsedate_to_datetime(item.findtext('pubDate')).astimezone(timezone.utc)
    description = item.findtext('description') or ''
    paragraphs = re.findall(r'<p[^>]*>(.*?)</p>', description, re.I | re.S)
    if kind == 'social' and len(paragraphs) >= 2:
        person = clean_html(paragraphs[0])
        summary = clean_html(paragraphs[1])
    else:
        person = ''
        summary = clean_html(description)
    if not url.startswith(('https://', 'http://')) or not title:
        raise ValueError('条目缺少标题或有效链接')
    return {'title': title, 'url': url, 'date': date.isoformat(), 'source': source,
            'summary': summary, 'person': person, 'tags': [clean_html(c.text) for c in item.findall('category') if c.text]}

def has_chinese(value):
    return bool(re.search(r'[\u4e00-\u9fff]', value or ''))

def load_title_cache():
    if not TRANSLATION_CACHE_PATH.exists():
        return {}
    raw = json.loads(TRANSLATION_CACHE_PATH.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('标题翻译缓存必须是 JSON 对象')
    return {key: value.get('zh', '').strip() for key, value in raw.items()
            if isinstance(key, str) and isinstance(value, dict) and isinstance(value.get('zh'), str)}

def remembered_translation(item):
    original = item.get('title_original') or item.get('title', '')
    translated = item.get('title') if item.get('title_original') else ''
    return original, translated

def localize_title(item, title_cache):
    original = item.get('title_original') or item['title']
    if has_chinese(item['title']):
        item.pop('title_original', None)
        return item
    translated = (title_cache.get(original) or '').strip()
    if not translated or not has_chinese(translated):
        item['title'] = original
        item.pop('title_original', None)
        return item
    item['title_original'] = original
    item['title'] = translated
    return item

def main():
    data = json.loads(DATA_PATH.read_text(encoding='utf-8')) if DATA_PATH.exists() else {'sources': {}}
    data.setdefault('sources', {})
    title_cache = load_title_cache()
    for source_key, source_data in data['sources'].items():
        for record in source_data.get('items', []):
            original, translated = remembered_translation(record)
            if original and translated and has_chinese(translated):
                title_cache.setdefault(original, translated)
    translations = {}
    if TRANSLATIONS_PATH.exists():
        translations = json.loads(TRANSLATIONS_PATH.read_text(encoding='utf-8'))
        for original, translated in translations.items():
            if isinstance(original, str) and isinstance(translated, str) and translated.strip():
                title_cache.setdefault(original, translated.strip())
    original_by_translation = {
        translated.strip(): original
        for original, translated in title_cache.items()
        if has_chinese(translated) and not has_chinese(original)
    }
    failures = []
    synced_at = datetime.now(timezone.utc).isoformat()
    for key, (source, url) in SOURCES.items():
        kind = 'social' if key == 'prodclub' else 'research'
        try:
            if key == 'anthropic':
                records = read_anthropic(url)
            elif key == 'deepseek':
                records = read_deepseek(url)
            else:
                items = read_feed(url)
                if not items:
                    raise ValueError('订阅源没有条目')
                records = [entry(item, source, kind) for item in items]
            if key == 'openai':
                records = [record for record in records if '研究' in record['tags']]
            # Reject a structurally changed page instead of replacing valid history with an empty list.
            if not records:
                raise ValueError('没有可用的条目')
            previous = data['sources'].get(key, {}).get('items', [])
            # Feeds may return only recent items, so keep the historic archive and refresh by URL.
            def normalize(record):
                item = dict(record)
                if key == 'openai':
                    slug = re.search(r'/index/([^/?#]+)', item['url'])
                    if slug:
                        item['url'] = 'https://openai.com/zh-Hans-CN/index/' + slug.group(1)
                if key == 'deepseek':
                    # Earlier builds used a raw version anchor without the page's visible heading ID.
                    anchor = re.search(r'#(\d{4}-\d{2}-\d{2})$', item['url'])
                    if anchor:
                        item['url'] = item['url'].rsplit('#', 1)[0] + '#时间-' + anchor.group(1)
                return item

            merged = {}
            for record in previous:
                item = normalize(record)
                if item.get('title_original'):
                    item['title'] = item['title_original']
                    item.pop('title_original', None)
                elif item.get('title') in original_by_translation:
                    item['title_original'] = original_by_translation[item['title']]
                    item['title'] = item['title_original']
                localize_title(item, title_cache)
                merged[item['url']] = item
            for record in records:
                item = normalize(record)
                original, translated = remembered_translation(item)
                if original and translated and has_chinese(translated):
                    title_cache.setdefault(original, translated)
                localize_title(item, title_cache)
                merged[item['url']] = item
            # Preserve translations for items that fresh feeds temporarily stop returning.
            for item in merged.values():
                localize_title(item, title_cache)
            cutoff = datetime.now(timezone.utc) - timedelta(days=90 if kind == 'research' else 180)
            kept = [record for record in merged.values() if datetime.fromisoformat(record['date']) >= cutoff]
            kept.sort(key=lambda record: record['date'], reverse=True)
            data['sources'][key] = {'name': source, 'kind': kind, 'url': url,
                                     'updated': synced_at, 'items': kept}
            print(f'{source}: {len(kept)} 条')
        except Exception as exc:
            failures.append(f'{source}: {exc}')
            print(f'更新失败，保留上次数据：{source}: {exc}', file=sys.stderr)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    structured_cache = {}
    for original, translated in sorted(title_cache.items()):
        if translated:
            structured_cache[original] = {'zh': translated}
    TRANSLATION_CACHE_PATH.write_text(
        json.dumps(structured_cache, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    if failures:
        # A partial run must not claim that every source is current.
        previous_updated = json.loads(DATA_PATH.read_text(encoding='utf-8')).get('updated') if DATA_PATH.exists() else None
        if previous_updated:
            data['updated'] = previous_updated
        else:
            data.pop('updated', None)
    else:
        data['updated'] = synced_at
    failed_sources = {failure.split(':', 1)[0] for failure in failures}
    for key, source_data in data['sources'].items():
        if source_data.get('name') not in failed_sources:
            source_data['updated'] = data.get('updated', source_data.get('updated', synced_at))
    DATA_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if failures:
        print('部分来源更新失败：' + '; '.join(failures), file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
