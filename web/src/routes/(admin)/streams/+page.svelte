<script lang="ts">
	import { onMount } from 'svelte';
	import { resolve } from '$app/paths';
	import { Cctv, Plus } from '@lucide/svelte';
	import type { LiveIdentity } from '#lib/generated/contract.ts';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Empty from '#lib/components/ui/empty/index.ts';
	import BarnMap from '#lib/components/barn-map.svelte';
	import CameraPicture from '#lib/components/camera-picture.svelte';
	import FilterChips from '#lib/components/filter-chips.svelte';
	import LiveNaming from '#lib/components/live-naming.svelte';
	import MonitoringBanner from '#lib/components/monitoring-banner.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import Pill from '#lib/components/pill.svelte';
	import StatusDot from '#lib/components/status-dot.svelte';
	import { plural } from '#lib/format.ts';
	import { cameraStatusBadge } from '#lib/monitoring.ts';
	import { getCameras } from '#lib/remote/camera.remote.ts';
	import { getDetectorPresets } from '#lib/remote/detector.remote.ts';
	import { getBarnMaps, getIndividualKinds, getSeenAcross } from '#lib/remote/identities.remote.ts';
	import { useRuntimeStatus } from '#lib/hooks/runtime-status.svelte.ts';
	import CameraHistory from './camera-history.svelte';
	const cameras = $derived(await getCameras());
	const { presets } = await getDetectorPresets();
	const kinds = $derived((await getIndividualKinds()).filter(({ followed }) => followed));
	const seen = $derived(await Promise.all(kinds.map(({ id }) => getSeenAcross(id))));
	const maps = $derived(await getBarnMaps());
	const monitor = useRuntimeStatus();
	const runtime = $derived(monitor.runtime);
	const stale = $derived(monitor.stale);
	const dots = { ok: 'ok', warn: 'warn', bad: 'bad', neutral: 'idle' } as const;
	let view = $state<'live' | 'history'>('live');
	// The individual whose pill was tapped, to say who it is.
	let naming = $state<LiveIdentity | null>(null);
	const SEEN_REFRESH = 5_000;
	onMount(() => {
		const timer = setInterval(() => {
			if (view !== 'live' || naming || document.hidden) return;
			for (const live of [getBarnMaps(), ...kinds.map(({ id }) => getSeenAcross(id))])
				live.refresh().catch(() => undefined);
		}, SEEN_REFRESH);
		return () => clearInterval(timer);
	});
</script>

<section class="page">
	<PageHeader title="Cameras">
		{#snippet actions()}
			{#if cameras.length}
				<Button href={resolve('streams/add')}>
					<Plus data-icon="inline-start" aria-hidden="true" />Add camera
				</Button>
			{/if}
		{/snippet}
	</PageHeader>
	<MonitoringBanner />
	{#if cameras.length}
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
	{/if}
	{#if cameras.length && view === 'history'}
		<CameraHistory />
	{:else if cameras.length}
		<ul class="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
			{#each maps as map (map.picture)}
				<li class="min-w-0 md:col-span-2 2xl:row-span-2">
					<BarnMap {map} onpill={(box) => (naming = box.identity)} selected={naming?.sighting} />
				</li>
			{/each}
			{#each cameras as camera (camera.id)}
				{const status = $derived(runtime.cameras.find((item) => item.id === camera.id))}
				{const here = $derived(
					seen.flatMap(({ cameras }) => cameras.filter(({ id }) => id === camera.id))
				)}
				{const names = $derived(here.flatMap(({ names }) => names))}
				{const unnamed = $derived(here.reduce((sum, { unnamed }) => sum + unnamed, 0))}
				{const monitored = $derived(camera.detectors.length > 0)}
				{const badge = $derived(
					monitored
						? cameraStatusBadge(status, runtime, stale)
						: { label: 'Live view only', tone: 'neutral' as const }
				)}
				<li class="flex min-w-0 flex-col gap-2">
					<div class="group relative">
						<CameraPicture
							id={camera.id}
							label={camera.name}
							{monitored}
							onpill={(box) => (naming = box.identity)}
							selected={naming?.sighting}
						>
							{#snippet caption()}
								<div
									class="flex w-full min-w-0 flex-wrap items-end justify-between gap-x-3 gap-y-1.5"
								>
									<div class="flex min-w-0 items-center gap-2">
										<StatusDot tone={dots[badge.tone]} />
										<p class="min-w-0 truncate text-sm font-semibold">{camera.name}</p>
										{#if badge.tone !== 'ok'}
											<p class="shrink-0 text-xs text-media-foreground/75">{badge.label}</p>
										{:else}<span class="sr-only">{badge.label}</span>{/if}
									</div>
									<div class="flex flex-wrap justify-end gap-1.5">
										{#each camera.detectors as { id, name, preset } (id)}
											<Pill tone="category" seed={preset?.id ?? name}>
												{presets.find((item) => item.id === preset?.id)?.name ?? name}
											</Pill>
										{/each}
									</div>
								</div>
							{/snippet}
						</CameraPicture>
						<a
							href={resolve(`streams/${encodeURIComponent(camera.id)}`)}
							class="absolute inset-0 z-10 rounded-xl outline-none focus-visible:ring-[3px] focus-visible:ring-ring/70"
							aria-label={`Open ${camera.name}`}
						></a>
					</div>
					{#if monitored && (names.length || unnamed)}
						<div class="flex flex-wrap items-center gap-1.5">
							{#each names as name, index (index)}
								<Pill tone="neutral">{name}</Pill>
							{/each}
							{#if unnamed}
								<span class="text-xs text-muted-foreground">
									{names.length ? '+' : ''}{plural(unnamed, ['# unnamed', '# unnamed'])}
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
				<Button href={resolve('streams/add')}>Add your first camera</Button>
			</Empty.Content>
		</Empty.Root>
	{/if}
</section>
