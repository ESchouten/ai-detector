import nodeAdapter from '@sveltejs/adapter-node';
import { sveltekit } from '@sveltejs/kit/vite';
import { vitePreprocess } from '@sveltejs/vite-plugin-svelte';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig, type PluginOption } from 'vite';
import devtoolsJson from 'vite-plugin-devtools-json';
import { wuchale } from 'wuchale/vite';
import desktopAdapter from './desktop/adapter.ts';

const target = process.env.AI_DETECTOR_WEB_TARGET?.trim().toLowerCase() || 'node';

export default defineConfig({
	define: {
		__AI_DETECTOR_WEB_TARGET__: JSON.stringify(target)
	},
	server: {
		allowedHosts: ['.local']
	},
	// Wuchale replaces interface text with catalog lookups before Svelte compiles it.
	// Its hot-update hook returns `false` to skip a file, which Vite's types do not describe.
	plugins: [
		tailwindcss(),
		wuchale() as PluginOption,
		sveltekit({
			preprocess: vitePreprocess(),
			compilerOptions: {
				experimental: { async: true },
				// The shadcn components stay as published.
				warningFilter: ({ filename }) => !/[\\/]components[\\/]ui[\\/]/.test(filename ?? '')
			},
			adapter:
				target === 'node'
					? nodeAdapter()
					: desktopAdapter({ target, version: process.env.APP_VERSION ?? '0.0.0' }),
			experimental: { remoteFunctions: true }
		}),
		devtoolsJson()
	]
});
