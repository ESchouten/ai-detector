<script lang="ts">
	import { LoaderCircle, Pause, Play, RotateCw, X } from '@lucide/svelte';
	import { toast } from 'svelte-sonner';
	import { Button, type ButtonSize } from '#lib/components/ui/button/index.ts';
	import { useRuntimeStatus } from '#lib/hooks/runtime-status.svelte.ts';
	import type { MonitoringAction } from '#lib/monitoring.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import { startDetector, stopDetector } from '#lib/remote/runtime.remote.ts';

	let {
		action,
		size = 'default'
	}: {
		action: MonitoringAction | null;
		size?: ButtonSize;
	} = $props();
	const monitor = useRuntimeStatus();
	let pending = $state(false);
	const labels: Record<MonitoringAction, string> = {
		start: 'Start monitoring',
		retry: 'Try again',
		cancel: 'Cancel',
		pause: 'Pause monitoring'
	};
	const icons = { start: Play, retry: RotateCw, cancel: X, pause: Pause };
	const starts = $derived(action === 'start' || action === 'retry');

	async function run() {
		pending = true;
		try {
			await (starts ? startDetector() : stopDetector());
			await refresh(monitor.query);
		} catch (cause) {
			toast.error(
				errorMessage(
					cause,
					'The request could not be completed. Check that AI Detector is still open.'
				)
			);
		} finally {
			pending = false;
		}
	}
</script>

{#if action}
	{const Icon = $derived(pending ? LoaderCircle : icons[action])}
	<Button
		{size}
		variant={starts ? 'default' : 'outline'}
		disabled={pending || monitor.stale}
		onclick={run}
	>
		<Icon data-icon="inline-start" class={pending ? 'animate-spin' : ''} aria-hidden="true" />
		{labels[action]}
	</Button>
{/if}
