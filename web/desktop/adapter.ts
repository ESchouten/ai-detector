import { execFileSync } from 'node:child_process';
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import type { Adapter } from '@sveltejs/kit';

/** Compiles the application, its files and Bun into one program that needs nothing installed. */
export default function desktopAdapter(options: { target: string; version: string }): Adapter {
	return {
		name: 'desktop',
		adapt(builder) {
			const work = builder.getBuildDirectory('desktop');
			rmSync(work, { recursive: true, force: true });
			mkdirSync(work, { recursive: true });
			const files = builder.writeClient(join(work, 'client'));
			builder.generateServerInstance(join(work, 'server.js'));
			const start = relative(work, join(import.meta.dirname, 'application.ts'));
			writeFileSync(
				join(work, 'index.js'),
				[
					`import { startApplication } from ${specifier(start)};`,
					...files.map(
						(file, index) =>
							`import file${index} from ${specifier(join('client', file))} with { type: 'file' };`
					),
					`await startApplication({`,
					`	files: new Map([${files.map((file, index) => `[${specifier(file, '/')}, file${index}]`)}]),`,
					`	immutable: '/${builder.getAppPath()}/immutable/',`,
					`	load: () => import('./server.js')`,
					`});`
				].join('\n')
			);
			const windows = options.target.startsWith('windows-');
			rmSync('dist', { recursive: true, force: true });
			execFileSync(
				'bun',
				[
					'build',
					'--compile',
					`--target=bun-${options.target}`,
					...(windows
						? [
								'--windows-hide-console',
								'--windows-icon=../distribution/windows/artwork/app.ico',
								'--windows-title=AI Detector',
								'--windows-publisher=AI Detector',
								'--windows-description=AI Detector camera monitoring',
								`--windows-version=${options.version}`
							]
						: []),
					join(work, 'index.js'),
					'--outfile',
					join('dist', 'ai-detector-web')
				],
				{ stdio: 'inherit' }
			);
		}
	};
}

function specifier(path: string, prefix = './'): string {
	return JSON.stringify(`${prefix}${path.replaceAll('\\', '/')}`);
}
