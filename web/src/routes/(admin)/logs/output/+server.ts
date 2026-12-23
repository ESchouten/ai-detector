import { createHash } from 'node:crypto';
import type { RequestHandler } from './$types';
import { detector } from '#lib/server/detector-service.ts';
import { webLog } from '#lib/server/web-log.ts';

export const GET: RequestHandler = async ({ request }) => {
	const text = [await detector.log.read(), await webLog.read()]
		.filter(Boolean)
		.join('\n--- Web application ---\n');
	const etag = `"${createHash('sha256').update(text).digest('hex')}"`;
	const headers = {
		'Content-Type': 'text/plain; charset=utf-8',
		'Cache-Control': 'private, no-cache',
		ETag: etag
	};
	return request.headers.get('If-None-Match') === etag
		? new Response(null, { status: 304, headers })
		: new Response(text, { headers });
};
