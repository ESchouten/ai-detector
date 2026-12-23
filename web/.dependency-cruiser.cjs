/** @type {import('dependency-cruiser').IConfiguration} */
module.exports = {
	forbidden: [
		{
			name: 'no-application-cycles',
			severity: 'error',
			comment: 'Feature code must have an unambiguous dependency direction.',
			from: { path: '^(src/|desktop/)', pathNot: '^src/lib/components/ui/' },
			to: { circular: true }
		},
		{
			name: 'desktop-runtime-does-not-import-web-features',
			severity: 'error',
			from: { path: '^desktop/' },
			to: { path: '^src/' }
		},
		{
			name: 'server-does-not-import-presentation',
			severity: 'error',
			from: { path: '^src/lib/server/' },
			to: { path: '^src/(routes/|lib/(remote|components)/)' }
		},
		{
			name: 'remote-handlers-use-server-services',
			severity: 'error',
			from: { path: '^src/lib/remote/' },
			to: { path: '^src/(routes/|lib/remote/)' }
		},
		{
			name: 'browser-code-does-not-import-server',
			severity: 'error',
			from: { path: '^src/(lib/(components|hooks)/|routes/.*\\.svelte$)' },
			to: { path: '^src/lib/server/' }
		},
		{
			name: 'browser-and-remote-code-do-not-import-node',
			severity: 'error',
			from: { path: '^src/(lib/(remote|components|hooks)/|routes/.*\\.svelte$)' },
			to: { dependencyTypes: ['core'] }
		},
		{
			name: 'shared-models-stay-independent',
			severity: 'error',
			from: {
				path: '^src/lib/((schema|runtime|detections|individuals|live-boxes|locales)\\.ts$|generated/)'
			},
			to: {
				pathNot:
					'^src/lib/((schema|runtime|detections|individuals|live-boxes|locales)\\.ts$|generated/)|(?:^|/)node_modules/valibot/'
			}
		},
		{
			name: 'only-its-own-parts-know-a-kind',
			comment: 'The application is about individuals of any kind; see src/lib/kinds/index.ts.',
			severity: 'error',
			from: { pathNot: '^src/lib/(kinds|server/providers)/' },
			to: { path: '^src/lib/kinds/', pathNot: '^src/lib/kinds/index\\.ts$' }
		},
		{
			name: 'resolve-project-imports',
			severity: 'error',
			from: {},
			to: {
				couldNotResolve: true,
				path: '^(src/|\\$lib/|\\.\\.?/)',
				// SvelteKit generates each route's ./$types during check/build.
				pathNot: '\\$types$'
			}
		}
	],
	options: {
		doNotFollow: { path: 'node_modules' },
		tsConfig: { fileName: 'tsconfig.json' },
		webpackConfig: { fileName: 'tools/dependency-resolution.mjs' },
		tsPreCompilationDeps: true,
		exclude: { path: '\\.svelte-kit/' },
		enhancedResolveOptions: {
			extensions: ['.ts', '.js', '.svelte', '.json'],
			exportsFields: ['exports'],
			conditionNames: ['svelte', 'import', 'node', 'default']
		}
	}
};
