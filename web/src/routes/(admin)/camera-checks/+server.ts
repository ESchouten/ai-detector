import type { RequestHandler } from '@sveltejs/kit';
import * as v from 'valibot';
import { connectCamera } from '#lib/server/cameras/index.ts';

const checkInput = v.object({ source: v.pipe(v.string(), v.trim(), v.minLength(1)) });

export const POST: RequestHandler = async ({ request }) => {
	const { source } = v.parse(checkInput, await request.json());
	try {
		const result = await connectCamera(source, request.signal);
		return Response.json(result, { headers: { 'Cache-Control': 'no-store' } });
	} catch (cause) {
		if (request.signal.aborted) return new Response(null, { status: 499 });
		throw cause;
	}
};
