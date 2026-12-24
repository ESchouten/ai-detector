<script lang="ts">
	import { resolve } from '$app/paths';
	import { Button } from '#lib/components/ui/button/index.ts';
	import AttentionBanner from './attention-banner.svelte';
	import MonitoringControl from './monitoring-control.svelte';
	import { useRuntimeStatus } from '#lib/hooks/runtime-status.svelte.ts';

	// Quiet while monitoring works; says so on the page when cameras are not protected.
	const monitor = useRuntimeStatus();
	const summary = $derived(monitor.summary);
</script>

{#if summary.attention}
	<AttentionBanner
		tone={summary.tone === 'bad' ? 'bad' : 'warn'}
		title={summary.label}
		detail={summary.detail}
	>
		{#snippet actions()}
			{#if summary.action === 'start' || summary.action === 'retry'}
				<MonitoringControl action={summary.action} size="sm" />
			{/if}
			<Button href={resolve('status')} variant="ghost" size="sm">Details</Button>
		{/snippet}
	</AttentionBanner>
{/if}
