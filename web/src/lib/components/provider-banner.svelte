<script lang="ts">
	import { resolve } from '$app/paths';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { keepFresh } from '#lib/hooks/keep-fresh.ts';
	import { getProviderNotices } from '#lib/remote/identities.remote.ts';
	import AttentionBanner from './attention-banner.svelte';

	// Quiet while the connected systems answer; otherwise names stop coming without a word.
	keepFresh(10, () => [getProviderNotices()]);
</script>

{#each await getProviderNotices() as { kind, title, detail } (title)}
	<AttentionBanner tone="warn" {title} {detail}>
		{#snippet actions()}
			<Button
				href={resolve(`identities?kind=${kind}#identity-providers`)}
				variant="ghost"
				size="sm"
			>
				Details
			</Button>
		{/snippet}
	</AttentionBanner>
{/each}
