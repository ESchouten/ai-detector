import { readdir, readFile, lstat } from 'node:fs/promises';
import { arch, cpus, platform, release, totalmem } from 'node:os';
import path from 'node:path';
import { stripVTControlCharacters } from 'node:util';
import { preview, version } from '../version.ts';
import { isMissingFile, readJson } from './json-file.ts';
import { sanitizeTextForLogs } from './logs.ts';
import type { ZipEntry } from './zip-download.ts';

const SECRET_FIELD = /^(?:key|token|password|secret|headers|authorization|chat|topic)$/i;

/** Redact structured settings and the same credentials wherever a library printed them. */
function diagnosticRedactor(...documents: unknown[]) {
	const secrets = new Set<string>();
	function settings(value: unknown, sensitive = false, parent?: string): unknown {
		if (typeof value === 'string') {
			if (sensitive) {
				if (value.length >= 4) secrets.add(value);
				const credential = value.replace(/^(?:Bearer|Basic)\s+/i, '');
				if (credential.length >= 4) secrets.add(credential);
				return '***';
			}
			return sanitizeTextForLogs(value);
		}
		if (Array.isArray(value)) return value.map((item) => settings(item, sensitive, parent));
		if (value && typeof value === 'object')
			return Object.fromEntries(
				Object.entries(value).map(([key, item]) => [
					// A camera's address names its detection area and its places.
					sanitizeTextForLogs(key),
					settings(
						item,
						// Whoever has the health check's or a webhook's address can ping it.
						// A Telegram recipient someone named by its chat number would show that number.
						sensitive ||
							SECRET_FIELD.test(key) ||
							((parent === 'health' || parent === 'webhook') && key === 'url') ||
							(key === 'label' && item === (value as { chat?: unknown }).chat),
						key
					)
				])
			);
		return value;
	}
	const redacted = documents.map((document) => settings(document));
	const ordered = Array.from(secrets).sort((a, b) => b.length - a.length);
	function text(input: string): string {
		for (const secret of ordered) input = input.replaceAll(secret, '***');
		return sanitizeTextForLogs(stripVTControlCharacters(input));
	}
	function value(item: unknown): unknown {
		if (typeof item === 'string') return text(item);
		if (Array.isArray(item)) return item.map(value);
		if (item && typeof item === 'object')
			return Object.fromEntries(
				Object.entries(item).map(([key, entry]) => [text(key), value(entry)])
			);
		return item;
	}
	return { documents: redacted, text, value };
}

type DiagnosticRedactor = ReturnType<typeof diagnosticRedactor>;

const INDIVIDUAL_JSON_FILES = ['exits.json', 'places.json'] as const;
const INDIVIDUAL_JSONL_FILES = [
	'agrigate.jsonl',
	'agrigate.jsonl.1',
	'passages.jsonl',
	'passages.jsonl.1'
] as const;

function redactJsonl(content: string, redact: DiagnosticRedactor): string {
	return content
		.split(/\r?\n/)
		.map((line) => {
			if (!line) return '';
			try {
				return JSON.stringify(redact.value(JSON.parse(line)));
			} catch {
				return redact.text(line);
			}
		})
		.join('\n');
}

async function* individualDiagnosticFiles(
	directory: string,
	redact: DiagnosticRedactor
): AsyncGenerator<ZipEntry> {
	const individuals = path.join(directory, 'individuals');
	for (const name of INDIVIDUAL_JSON_FILES) {
		try {
			const raw = await readFile(path.join(individuals, name), 'utf8');
			yield {
				name: `individuals/${name}`,
				content: JSON.stringify(redact.value(JSON.parse(raw)), null, 2)
			};
		} catch (error) {
			if (!isMissingFile(error))
				yield {
					name: `individuals/${name}`,
					content: JSON.stringify({ unreadable: (error as Error).name }, null, 2)
				};
		}
	}
	for (const name of INDIVIDUAL_JSONL_FILES) {
		try {
			const content = await readFile(path.join(individuals, name), 'utf8');
			yield { name: `individuals/${name}`, content: redactJsonl(content, redact) };
		} catch (error) {
			if (!isMissingFile(error))
				yield {
					name: `individuals/${name}`,
					content: JSON.stringify({ unreadable: (error as Error).name })
				};
		}
	}
}

async function entries(directory: string) {
	try {
		return await readdir(directory, { withFileTypes: true });
	} catch (error) {
		if (isMissingFile(error)) return [];
		throw error;
	}
}

/** Collect support evidence only: never images, session credentials or raw settings backups. */
export async function* diagnosticFiles(
	directory: string,
	runtime: unknown
): AsyncGenerator<ZipEntry> {
	const documents = await Promise.all(
		['config.json', 'app.json'].map(async (name) => {
			try {
				const document = await readJson<Record<string, unknown>>(path.join(directory, name));
				if (name === 'app.json' && document) delete document.devices;
				return document;
			} catch (error) {
				return { unreadable: (error as Error).name };
			}
		})
	);
	const redact = diagnosticRedactor(...documents);
	yield {
		name: 'README.txt',
		content:
			'AI Detector diagnostics\n\nIncludes available rotated logs, the latest TensorRT and Windows ML build logs, runtime details and redacted settings. No recordings are included. Review the files before sharing: logs may include local paths and camera addresses.\n'
	};
	yield {
		name: 'system.json',
		content: JSON.stringify(
			{
				version,
				preview,
				platform: platform(),
				release: release(),
				architecture: arch(),
				cpu: cpus()[0]?.model,
				memory: totalmem(),
				node: process.version,
				runtime
			},
			// Each value on its own: in the finished text an address runs on into the JSON after it.
			(_, value) => (typeof value === 'string' ? redact.text(value) : value),
			2
		)
	};
	for (const [index, name] of ['config.json', 'app.json'].entries())
		yield { name: `settings/${name}`, content: JSON.stringify(redact.documents[index], null, 2) };
	for (const entry of await entries(path.join(directory, 'logs'))) {
		if (!entry.isFile() || !/\.log(?:\.\d+)?$/.test(entry.name)) continue;
		yield {
			name: `logs/${entry.name}`,
			content: redact.text(await readFile(path.join(directory, 'logs', entry.name), 'utf8'))
		};
	}
	// Individual exit-finding, provider and causal passage diagnostics (never images or sightings).
	yield* individualDiagnosticFiles(directory, redact);
	// TensorRT engines and the models Windows ML compiled: the eight latest build logs of each.
	for (const [folder, name] of [
		['tensorrt', 'tensorrt'],
		['compiled', 'windows-ml']
	]) {
		const prepared = path.join(directory, 'models', 'prepared', folder);
		const builds: { file: string; name: string; modified: number }[] = [];
		for (const entry of await entries(prepared)) {
			if (!entry.isDirectory() || !/^[a-f0-9]{64}$/.test(entry.name)) continue;
			const file = path.join(prepared, entry.name, 'build.log');
			try {
				const info = await lstat(file);
				if (info.isFile()) builds.push({ file, name: entry.name, modified: info.mtimeMs });
			} catch (error) {
				if (!isMissingFile(error)) throw error;
			}
		}
		for (const build of builds.sort((a, b) => b.modified - a.modified).slice(0, 8))
			yield {
				name: `${name}/${build.name}/build.log`,
				content: redact.text(await readFile(build.file, 'utf8'))
			};
	}
}
