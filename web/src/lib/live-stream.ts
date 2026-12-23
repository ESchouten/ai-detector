import type { LiveFrame } from './generated/contract.js';

/**
 * Everything a page shows live travels over one connection: a browser allows about six to an
 * address without HTTPS, and one per camera used them up, which left the rest of the page waiting.
 */
export interface LiveRecord {
	camera: string;
	/** Its newest picture, a JPEG file; an empty one says that there are no more. */
	picture?: Uint8Array;
	/** What a detector found on it; null when no detector says any longer what is there. */
	frame?: LiveFrame | null;
}

/** A record as bytes: the length of its description, that description, and the picture. */
export function liveRecord({ picture, ...description }: LiveRecord): Uint8Array {
	const header = new TextEncoder().encode(
		JSON.stringify({ ...description, picture: picture?.length })
	);
	const record = new Uint8Array(4 + header.length + (picture?.length ?? 0));
	new DataView(record.buffer).setUint32(0, header.length);
	record.set(header, 4);
	if (picture) record.set(picture, 4 + header.length);
	return record;
}

/** Collects what arrives and hands out each record once it is complete. */
export class LiveRecords {
	private pending = new Uint8Array(0);

	read(chunk: Uint8Array): LiveRecord[] {
		const bytes = new Uint8Array(this.pending.length + chunk.length);
		bytes.set(this.pending);
		bytes.set(chunk, this.pending.length);
		const view = new DataView(bytes.buffer);
		const records: LiveRecord[] = [];
		let start = 0;
		while (bytes.length >= start + 4) {
			const body = start + 4 + view.getUint32(start);
			if (bytes.length < body) break;
			const { picture, ...description }: Omit<LiveRecord, 'picture'> & { picture?: number } =
				JSON.parse(new TextDecoder().decode(bytes.subarray(start + 4, body)));
			const end = body + (picture ?? 0);
			if (bytes.length < end) break;
			records.push({
				...description,
				...(picture === undefined ? {} : { picture: bytes.slice(body, end) })
			});
			start = end;
		}
		this.pending = bytes.slice(start);
		return records;
	}
}

/** Per camera, who on the page is told of something. */
class Audience<Value> {
	private readonly listeners = new Map<string, Set<(value: Value) => void>>();

	get cameras(): string[] {
		return Array.from(this.listeners.keys()).sort();
	}

	has(camera: string): boolean {
		return this.listeners.has(camera);
	}

	add(camera: string, listener: (value: Value) => void): void {
		const listeners = this.listeners.get(camera) ?? new Set();
		this.listeners.set(camera, listeners.add(listener));
	}

	/** Whether this was the camera's last listener. */
	remove(camera: string, listener: (value: Value) => void): boolean {
		const listeners = this.listeners.get(camera);
		listeners?.delete(listener);
		if (listeners?.size) return false;
		return this.listeners.delete(camera);
	}

	tell(camera: string, value: Value): void {
		for (const listener of this.listeners.get(camera) ?? []) listener(value);
	}
}

type Read = (query: string, signal: AbortSignal) => Promise<ReadableStream<Uint8Array>>;
type Found = Map<string, { frame: LiveFrame; expires: ReturnType<typeof setTimeout> }>;

const RECONNECT_MS = 5000;

/** The page's one connection, for whatever is shown of whichever camera. */
export class LiveStream {
	private readonly pictures = new Audience<string | null>();
	private readonly frames = new Audience<LiveFrame[]>();
	/** Per camera, the address of its newest picture and what each detector found last. */
	private readonly shown = new Map<string, string>();
	private readonly found = new Map<string, Found>();
	/** The cameras without more pictures; asking for one again takes a new connection. */
	private readonly ended = new Set<string>();
	private readonly read: Read;
	private connection: AbortController | undefined;
	private query = '';
	private changing = false;

	constructor(read: Read) {
		this.read = read;
	}

	/** Tells the address of each new picture of a camera, or null when there are no more. */
	onPicture(camera: string, listener: (picture: string | null) => void): () => void {
		if (this.ended.delete(camera)) this.query = '';
		this.pictures.add(camera, listener);
		const shown = this.shown.get(camera);
		if (shown) listener(shown);
		this.change();
		return () => {
			if (this.pictures.remove(camera, listener)) this.show(camera, null);
			this.change();
		};
	}

	/** Tells what the detectors find on a camera, a frame of each. */
	onFrames(camera: string, listener: (frames: LiveFrame[]) => void): () => void {
		this.frames.add(camera, listener);
		listener(this.framesOf(camera));
		this.change();
		return () => {
			if (this.frames.remove(camera, listener)) this.forget(camera);
			this.change();
		};
	}

	private framesOf(camera: string): LiveFrame[] {
		return Array.from(this.found.get(camera)?.values() ?? [], ({ frame }) => frame);
	}

	private show(camera: string, picture: string | null) {
		const previous = this.shown.get(camera);
		if (picture) this.shown.set(camera, picture);
		else this.shown.delete(camera);
		this.pictures.tell(camera, picture);
		if (previous) URL.revokeObjectURL(previous);
	}

	private find(frame: LiveFrame) {
		const { camera, detector, valid_for } = frame;
		const found: Found = this.found.get(camera) ?? new Map();
		clearTimeout(found.get(detector)?.expires);
		// Boxes of long ago say nothing of the picture they are drawn on.
		const expires = setTimeout(() => {
			found.delete(detector);
			this.frames.tell(camera, this.framesOf(camera));
		}, valid_for * 1000);
		this.found.set(camera, found.set(detector, { frame, expires }));
		this.frames.tell(camera, this.framesOf(camera));
	}

	private forget(camera: string) {
		for (const { expires } of this.found.get(camera)?.values() ?? []) clearTimeout(expires);
		if (this.found.delete(camera)) this.frames.tell(camera, []);
	}

	private take({ camera, picture, frame }: LiveRecord) {
		if (picture && this.pictures.has(camera)) {
			if (!picture.length) this.ended.add(camera);
			else this.ended.delete(camera);
			this.show(
				camera,
				picture.length
					? URL.createObjectURL(new Blob([picture as BlobPart], { type: 'image/jpeg' }))
					: null
			);
		}
		if (frame === null) this.forget(camera);
		else if (frame && this.frames.has(camera)) this.find(frame);
	}

	/** One new connection for all that appears and leaves together. */
	private change() {
		if (this.changing) return;
		this.changing = true;
		queueMicrotask(() => {
			this.changing = false;
			const query = new URLSearchParams([
				...this.pictures.cameras.map((camera) => ['picture', camera]),
				...this.frames.cameras.map((camera) => ['frames', camera])
			]).toString();
			if (query !== this.query) this.connect(query);
		});
	}

	private connect(query: string) {
		this.connection?.abort();
		this.connection = undefined;
		this.query = query;
		if (query) void this.follow(query, (this.connection = new AbortController()));
	}

	private async follow(query: string, connection: AbortController) {
		try {
			const reader = (await this.read(query, connection.signal)).getReader();
			const records = new LiveRecords();
			for (let next = await reader.read(); !next.done; next = await reader.read())
				for (const record of records.read(next.value)) this.take(record);
		} catch {
			// The application is away, or another connection took over.
		}
		if (this.connection !== connection) return;
		// Whatever changes on the page connects again, and else some time does.
		this.query = '';
		for (const camera of this.frames.cameras) this.forget(camera);
		for (const camera of this.pictures.cameras) this.show(camera, null);
		setTimeout(() => this.change(), RECONNECT_MS);
	}
}
