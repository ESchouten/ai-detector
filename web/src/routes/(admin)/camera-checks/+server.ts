import type { RequestHandler } from '@sveltejs/kit';
import * as v from 'valibot';
import { connectCamera, CameraConnectionError } from '#lib/server/cameras/index.ts';

const checkInput = v.object({ source: v.pipe(v.string(), v.trim(), v.minLength(1)) });

export const POST: RequestHandler = async ({ request }) => {
	try {
		const input = v.safeParse(checkInput, await request.json().catch(() => null));
		if (!input.success)
			return Response.json(
				{ message: 'Choose a camera stream before checking its picture.' },
				{ status: 400 }
			);
		const result = await connectCamera(input.output.source, request.signal);
		return Response.json(result, { headers: { 'Cache-Control': 'no-store' } });
	} catch (cause) {
		if (request.signal.aborted) return new Response(null, { status: 499 });
		if (cause instanceof CameraConnectionError)
			return Response.json({ message: cause.message }, { status: 400 });
		throw cause;
	}
};
