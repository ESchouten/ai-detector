import type { LiveCameras, LiveFrame, LivePicture, Watch } from '../generated/contract.ts';
import { liveRecord, type LiveRecord } from '../live-stream.ts';

/** What someone looks at: the pictures of cameras, and what is found on cameras. */
type Watched = Pick<Watch, 'pictures' | 'frames'>;

interface Viewer {
	picture(camera: string, jpeg: Uint8Array): void;
	frame(frame: LiveFrame): void;
	/** The detector started or stopped, or reads other cameras now. */
	changed(): void;
}

/**
 * What the running detector sees now, passed on to whoever looks. Nothing is kept here: the
 * detector only makes what someone looks at, and the next is never far away.
 */
export class LiveView {
	private readonly viewers = new Map<Viewer, Watched>();
	private readonly given = new Set<string>();
	private send: ((command: Watch) => void) | undefined;

	/** A detector started, which `send` tells something. */
	begin(send: (command: Watch) => void): void {
		this.send = send;
		this.ask();
	}

	/** It stopped: nobody knows what is on its cameras now. */
	end(): void {
		this.send = undefined;
		this.given.clear();
		for (const viewer of this.viewers.keys()) viewer.changed();
	}

	take(message: LiveCameras | LivePicture | LiveFrame): void {
		switch (message.type) {
			case 'cameras':
				this.given.clear();
				for (const camera of message.cameras) this.given.add(camera);
				for (const viewer of this.viewers.keys()) viewer.changed();
				return;
			case 'picture': {
				const jpeg = Buffer.from(message.jpeg, 'base64');
				for (const [viewer, { pictures }] of this.viewers)
					if (pictures.includes(message.camera)) viewer.picture(message.camera, jpeg);
				return;
			}
			case 'frame':
				for (const [viewer, { frames }] of this.viewers)
					if (frames.includes(message.camera)) viewer.frame(message);
		}
	}

	/** Whether the detector reads this camera and so gives its pictures. */
	gives(camera: string): boolean {
		return this.given.has(camera);
	}

	/** Until the answer is called. */
	watch(viewer: Viewer, watched: Watched): () => void {
		this.viewers.set(viewer, watched);
		this.ask();
		return () => {
			if (this.viewers.delete(viewer)) this.ask();
		};
	}

	private ask() {
		const all = Array.from(this.viewers.values());
		this.send?.({
			type: 'watch',
			pictures: [...new Set(all.flatMap(({ pictures }) => pictures))],
			frames: [...new Set(all.flatMap(({ frames }) => frames))]
		});
	}
}

/** Why a connection of its own to a camera ends when the detector takes the camera. */
export const TAKEN = 'taken';

/** How long a camera's first and next picture are waited for, as its own connection does. */
const FIRST_PICTURE_MS = 20_000;
const NEXT_PICTURE_MS = 8000;

/** The pictures from a connection of its own to a camera, until the signal. */
type Connect = (source: string, signal: AbortSignal) => ReadableStream<Uint8Array>;

/**
 * Everything one page shows live, over one connection. A browser that falls behind gets the
 * newest picture and the newest boxes of each camera, and misses what was between.
 *
 * While the detector reads a camera, its pictures come from there: some cameras allow no second
 * connection, and each decodes the whole stream again. `connect` opens one to any other camera.
 */
export function createLiveStream(
	view: LiveView,
	pictures: { id: string; source: string }[],
	frames: string[],
	connect: Connect,
	signal: AbortSignal
): ReadableStream<Uint8Array> {
	const waiting = new Map<string, LiveRecord>();
	const connections = new Map<string, AbortController>();
	const timers = new Map<string, ReturnType<typeof setTimeout>>();
	let controller: ReadableStreamDefaultController<Uint8Array>;
	let release: () => void = () => {};
	let closed = false;

	function flush() {
		for (const [key, record] of waiting) {
			if ((controller.desiredSize ?? 0) <= 0) return;
			waiting.delete(key);
			controller.enqueue(liveRecord(record));
		}
	}
	function offer(key: string, record: LiveRecord) {
		if (closed) return;
		waiting.set(key, record);
		flush();
	}
	function picture(camera: string, jpeg: Uint8Array) {
		if (view.gives(camera)) expect(camera, NEXT_PICTURE_MS);
		offer(camera, { camera, picture: jpeg });
	}
	const ended = (camera: string) => offer(camera, { camera, picture: new Uint8Array(0) });
	function expect(camera: string, within: number) {
		clearTimeout(timers.get(camera));
		timers.set(
			camera,
			setTimeout(() => ended(camera), within)
		);
	}
	async function read(camera: string, source: string, connection: AbortController) {
		try {
			for await (const jpeg of connect(source, connection.signal)) picture(camera, jpeg);
		} catch {
			// The camera's own connection says in the log why it failed.
		}
		if (!connection.signal.aborted) ended(camera);
	}
	function open() {
		for (const { id, source } of pictures) {
			const own = connections.get(id);
			if (view.gives(id)) {
				own?.abort(TAKEN);
				connections.delete(id);
				expect(id, FIRST_PICTURE_MS);
			} else if (!own) {
				clearTimeout(timers.get(id));
				const connection = new AbortController();
				connections.set(id, connection);
				void read(id, source, connection);
			}
		}
	}
	function close() {
		if (closed) return;
		closed = true;
		signal.removeEventListener('abort', leave);
		release();
		for (const connection of connections.values()) connection.abort();
		for (const timer of timers.values()) clearTimeout(timer);
	}
	function leave() {
		close();
		controller.close();
	}

	return new ReadableStream<Uint8Array>({
		start(value) {
			controller = value;
			if (signal.aborted) return leave();
			signal.addEventListener('abort', leave, { once: true });
			const viewer: Viewer = {
				picture,
				frame: (frame) =>
					offer(`${frame.camera} ${frame.detector}`, { camera: frame.camera, frame }),
				changed() {
					for (const [key, { frame }] of waiting) if (frame) waiting.delete(key);
					for (const camera of frames) offer(`${camera} `, { camera, frame: null });
					open();
				}
			};
			release = view.watch(viewer, { pictures: pictures.map(({ id }) => id), frames });
			open();
		},
		pull: flush,
		cancel: close
	});
}
