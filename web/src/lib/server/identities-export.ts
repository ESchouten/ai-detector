import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { calendarDay } from '../format.ts';
import { version } from '../version.ts';
import type { IndividualsFolders, NamedSighting } from './individuals-folder.ts';
import { isMissingFile } from './json-file.ts';
import { zipDownload, type ZipEntry } from './zip-download.ts';

/** The pictures of the named sightings and a manifest.json describing each picture and its name. */
async function* identityFiles(
	individuals: IndividualsFolders,
	named: AsyncIterable<NamedSighting>
): AsyncGenerator<ZipEntry> {
	// As text, which takes the least memory: a large herd has tens of thousands of pictures.
	const photos: string[] = [];
	const names = new Set<string>();
	for await (const sighting of named) {
		const folder = individuals.of(sighting.kind);
		for (let crop = 1; crop <= sighting.crops; crop++) {
			const file = folder.picture(sighting.id, `crop-${crop}.jpg`)!;
			let sha256: string;
			try {
				sha256 = createHash('sha256')
					.update(await readFile(file))
					.digest('hex');
			} catch (error) {
				// The detector removed the sighting meanwhile.
				if (isMissingFile(error)) continue;
				throw error;
			}
			const name = `photos/${sighting.id}/crop-${crop}.jpg`;
			names.add(sighting.name);
			photos.push(
				JSON.stringify({
					key: `${sighting.id}-${crop}`,
					individual: sighting.name,
					kind: sighting.kind,
					label: sighting.label,
					t: new Date(sighting.seen).getTime() / 1000,
					camera: sighting.camera,
					track: sighting.track,
					source: sighting.source,
					confirmed: sighting.confirmed,
					monochrome: sighting.monochrome,
					visit: sighting.id,
					file: name,
					sha256,
					outline: sighting.outlines[crop - 1] ?? []
				})
			);
			yield { name, file };
		}
	}
	const about = {
		app: 'AI Detector',
		version,
		created: new Date().toISOString(),
		photo_key: "sighting id + '-' + picture; sha256 = hash of the jpg",
		label:
			'the class the individual was tracked as; individual is its name, which means one of its kind',
		source:
			'who gave the name: person, a reader by its name, such as ear-tag, or an identity provider, such as agrigate',
		track:
			'per-camera tracker ID (resets after a detector restart); group by (camera, track, date), and split by day for evaluation',
		confirmed: "true when a person answered Yes to the detector's own guess",
		monochrome:
			'true when every saved crop was monochrome (e.g. night infrared), or null if unrecorded',
		outline: 'the individual in the picture, as x, y points in its pixels',
		individuals: [...names].sort()
	};
	yield { name: 'manifest.json', pieces: manifest(about, photos) };
}

/** What the photos are, with each photo on a line of its own. */
function* manifest(about: object, photos: string[]): Generator<string> {
	yield JSON.stringify(about, null, 1).replace(/\n}$/, ',\n "photos": [');
	for (const [index, photo] of photos.entries()) yield `${index ? ',' : ''}\n${photo}`;
	yield '\n]}\n';
}

export async function exportIdentities(
	individuals: IndividualsFolders,
	request: Request
): Promise<Response> {
	const named = individuals.named();
	const { value: first } = await named.next();
	if (!first) return new Response('No identities named yet.', { status: 404 });
	async function* all() {
		yield first;
		yield* named;
	}
	return zipDownload(
		`AI-Detector-identities-${calendarDay(new Date())}.zip`,
		identityFiles(individuals, all()),
		request
	);
}
