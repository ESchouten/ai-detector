import { error } from '@sveltejs/kit';
import { fileMedia } from '#lib/server/file-media.ts';
import { individuals } from '#lib/server/individuals.ts';
import type { RequestHandler } from './$types';

export const GET: RequestHandler = ({ params, request }) => {
	const file = individuals.of(params.kind).picture(params.sighting, params.picture);
	if (!file) error(404, 'Picture not found.');
	return fileMedia(file, request, 'image/jpeg');
};
