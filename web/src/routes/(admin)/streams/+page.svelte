<script lang="ts">
	import { onMount } from 'svelte';
	import { resolve } from '$app/paths';
	import { Cctv, Plus } from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import * as Empty from '$lib/components/ui/empty';
	import CameraPicture from '$lib/components/camera-picture.svelte';
	import FilterChips from '$lib/components/filter-chips.svelte';
	import LiveNaming from '$lib/components/live-naming.svelte';
	import MonitoringBanner from '$lib/components/monitoring-banner.svelte';
	import PageHeader from '$lib/components/page-header.svelte';
	import Pill from '$lib/components/pill.svelte';
	import StatusDot from '$lib/components/status-dot.svelte';
	import { plural } from '$lib/format';
	import { isSeenFresh } from '$lib/individuals';
	import type { Identity, OverlayMode } from '$lib/live-preview';
	import { cameraStatusBadge } from '$lib/monitoring';
	import { getCameras } from '$lib/remote/camera.remote';
	import { getDetectorPresets } from '$lib/remote/detector.remote';
	import { getSeenAcross } from '$lib/remote/identities.remote';
	import { useRuntimeStatus } from '$lib/hooks/runtime-status.svelte';
	import CameraHistory from './camera-history.svelte';
	const cameras = $derived(await getCameras());
	const { presets } = await getDetectorPresets();
	const seenAcross = $derived(await getSeenAcross());
	const seenByCamera = $derived(new Map(seenAcross.cameras.map((entry) => [entry.id, entry])));
	const monitor = useRuntimeStatus();
	const runtime = $derived(monitor.runtime);
	const stale = $derived(monitor.stale);
	const dots = { ok: 'ok', warn: 'warn', bad: 'bad', neutral: 'idle' } as const;
	let view = $state<'live' | 'history'>('live');
	const OVERLAY_STORAGE_KEY = 'aidetector.cameraOverlayMode';
	let overlayMode = $state<OverlayMode>('compact');
	// The individual whose pill was tapped, to say who it is.
	let naming = $state<Identity | null>(null);
	let now = $state(Date.now());
	const SEEN_REFRESH = 5_000;
	function setOverlayMode(next: OverlayMode) {
		overlayMode = next;
		try {
			window.localStorage.setItem(OVERLAY_STORAGE_KEY, next);
		} catch {
			// Ignore storage errors in private browsing.
		}
	}
	onMount(() => {
		try {
			const saved = window.localStorage.getItem(OVERLAY_STORAGE_KEY);
			if (saved === 'compact' || saved === 'recognised' || saved === 'full' || saved === 'off') {
				overlayMode = saved;
			}
		} catch {
			// Ignore storage errors in private browsing.
		}
		const timer = setInterval(() => {
			now = Date.now();
			if (view !== 'live' || naming || document.hidden) return;
			void getSeenAcross()
				.refresh()
				.catch(() => undefined);
		}, SEEN_REFRESH);
		return () => clearInterval(timer);
	});
</script>

<section class="page">
	<PageHeader title="Cameras">
		{#snippet actions()}
			{#if cameras.length}
				<Button href={resolve('/streams/add')}>
					<Plus data-icon="inline-start" aria-hidden="true" />Add camera
				</Button>
			{/if}
		{/snippet}
	</PageHeader>
	<MonitoringBanner />
	{#if cameras.length}
		<div class="flex flex-wrap items-center justify-between gap-2">
			<FilterChips
				label="View"
				required
				value={view}
				options={[
					{ value: 'live', label: 'Live' },
					{ value: 'history', label: 'History' }
				]}
				onChange={(value) => (view = value ?? 'live')}
			/>
			{#if view === 'live'}
				<FilterChips
					label="Overlay"
					required
					value={overlayMode}
					options={[
						{ value: 'compact', label: /* @wc-ignore */ 'Compact' },
						{ value: 'recognised', label: /* @wc-ignore */ 'Recognised' },
						{ value: 'full', label: /* @wc-ignore */ 'Full' },
						{ value: 'off', label: /* @wc-ignore */ 'Off' }
					]}
					onChange={(value) => setOverlayMode(value ?? 'compact')}
				/>
			{/if}
		</div>
	{/if}
	{#if cameras.length && view === 'history'}
		<CameraHistory />
	{:else if cameras.length}
		<ul class="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
			{#each cameras as camera (camera.id)}
				{@const status = runtime.cameras.find((item) => item.id === camera.id)}
				{@const cameraSeen = seenByCamera.get(camera.id)}
				{@const badge = camera.monitored
					? cameraStatusBadge(status, runtime, stale)
					: { label: 'Live view only', tone: 'neutral' as const }}
				<li class="flex min-w-0 flex-col gap-2">
					<div class="group relative">
						<CameraPicture
							id={camera.id}
							label={camera.label}
							monitored={camera.monitored}
							onpill={(box) => (naming = box.identity)}
							selected={naming?.sighting}
							{overlayMode}
						>
							{#snippet caption()}
								<div
									class="flex w-full min-w-0 flex-wrap items-end justify-between gap-x-3 gap-y-1.5"
								>
									<div class="flex min-w-0 items-center gap-2">
										<StatusDot tone={dots[badge.tone]} />
										<p class="min-w-0 truncate text-sm font-semibold">{camera.label}</p>
										{#if badge.tone !== 'ok'}
											<p class="shrink-0 text-xs text-media-foreground/75">{badge.label}</p>
										{:else}<span class="sr-only">{badge.label}</span>{/if}
									</div>
									<div class="flex flex-wrap justify-end gap-1.5">
										{#each camera.rules as rule (rule.label)}
											<Pill tone="category" seed={rule.preset ?? rule.label}>
												{presets.find((preset) => preset.id === rule.preset)?.name ?? rule.label}
											</Pill>
										{/each}
									</div>
								</div>
							{/snippet}
						</CameraPicture>
						<a
							href={resolve(`/streams/${encodeURIComponent(camera.id)}`)}
							class="absolute inset-0 z-10 rounded-xl outline-none focus-visible:ring-[3px] focus-visible:ring-ring/70"
							aria-label={`Open ${camera.label}`}
						></a>
					</div>
					{#if camera.monitored && cameraSeen && isSeenFresh(cameraSeen.updated, now) && (cameraSeen.individuals.length || cameraSeen.unnamed > 0)}
						<div class="flex flex-wrap items-center gap-1.5">
							{#each cameraSeen.individuals as individual (individual.name)}
								<Pill tone="neutral">{individual.name}</Pill>
							{/each}
							{#if cameraSeen.unnamed > 0}
								<span class="text-xs text-muted-foreground">
									{cameraSeen.individuals.length ? '+' : ''}{plural(cameraSeen.unnamed, [
										'# unnamed',
										'# unnamed'
									])}
								</span>
							{/if}
						</div>
					{/if}
					{#if status?.error}
						<p role="alert" class="text-sm break-words text-danger-foreground">{status.error}</p>
					{/if}
					{#if status?.recordingError}
						<p role="alert" class="text-sm break-words text-danger-foreground">
							Recording: {status.recordingError}
						</p>
					{/if}
				</li>
			{/each}
		</ul>
		<LiveNaming bind:identity={naming} />
	{:else}
		<Empty.Root class="border border-dashed">
			<Empty.Header>
				<Empty.Media variant="icon"><Cctv aria-hidden="true" /></Empty.Media>
				<Empty.Title>No cameras yet</Empty.Title>
				<Empty.Description>
					Connect a camera to see its live picture and choose what to detect.
				</Empty.Description>
			</Empty.Header>
			<Empty.Content>
				<Button href={resolve('/streams/add')}>Add your first camera</Button>
			</Empty.Content>
		</Empty.Root>
	{/if}
</section>
