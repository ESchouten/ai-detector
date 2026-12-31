import { followedCameras } from '../../configuration.ts';
import type { Config } from '../../schema.ts';
import { UserError } from '../../user-error.ts';

const readerNames = ({ individuals }: Config, kind: string) =>
	Object.keys(individuals[kind]?.readers ?? {});

/** The followed cameras that every reader of a kind reads, by ID, or null without a reader. */
export function readerCameras(config: Config, kind: string): string[] | null {
	const names = readerNames(config, kind);
	if (!names.length) return null;
	return [...followedCameras(config, kind)].filter((id) =>
		names.every((name) => config.cameras[id].readers?.includes(name))
	);
}

/**
 * Every reader of a kind reads these cameras, of those the individuals are followed on, and no
 * other: none turns reading off, and a camera added later is not read until it is chosen.
 */
export function chooseReaderCameras(config: Config, kind: string, chosen: string[]): void {
	const readers = readerNames(config, kind);
	if (!readers.length) throw new UserError('This identity preset has no reader.');
	const followed = followedCameras(config, kind);
	for (const [id, camera] of Object.entries(config.cameras)) {
		const others = camera.readers?.filter((name) => !readers.includes(name)) ?? [];
		if (chosen.includes(id) && followed.has(id)) camera.readers = [...others, ...readers];
		else if (others.length) camera.readers = others;
		else delete camera.readers;
	}
}
