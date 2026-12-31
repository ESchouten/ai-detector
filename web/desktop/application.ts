import type { Server } from '@sveltejs/kit';
import { startDesktop } from './runtime.ts';

/** What the build puts together: the interface's files by their address, and the server itself. */
interface Application {
	files: Map<string, string>;
	/** Files below this address carry their content in their name and never change. */
	immutable: string;
	load(): Promise<{ server: Server }>;
}

export function startApplication({ files, immutable, load }: Application): Promise<void> {
	return startDesktop(async () => {
		const { server } = await load();
		await server.init({ env: process.env });
		return (request, owner) => {
			const { pathname } = new URL(request.url);
			const file = files.get(pathname);
			if (file)
				return new Response(Bun.file(file), {
					headers: {
						'Cache-Control': pathname.startsWith(immutable)
							? 'public, max-age=31536000, immutable'
							: 'max-age=0, must-revalidate'
					}
				});
			return server.respond(request, {
				getClientAddress: () => owner.requestIP(request)?.address ?? ''
			});
		};
	});
}
