<script lang="ts">
	import { resolve } from '$app/paths';
	import {
		Bell,
		BellOff,
		BellRing,
		ChevronRight,
		Plus,
		ScanFace,
		ScanSearch,
		Sparkles
	} from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Empty from '#lib/components/ui/empty/index.ts';
	import CategoryDot from '#lib/components/category-dot.svelte';
	import MonitoringBanner from '#lib/components/monitoring-banner.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import { cameraSummary } from '#lib/cameras.ts';
	import { alerted } from '#lib/configuration.ts';
	import { getConnections } from '#lib/remote/ai-connections.remote.ts';
	import { getRecipients } from '#lib/remote/alerts.remote.ts';
	import { getCameras } from '#lib/remote/camera.remote.ts';
	import { getDetectors, getDetectorPresets } from '#lib/remote/detector.remote.ts';

	const [detectors, cameras, recipients, { presets }, connections] = $derived(
		await Promise.all([
			getDetectors(),
			getCameras(),
			getRecipients(),
			getDetectorPresets(),
			getConnections()
		])
	);
	const unwatched = $derived(cameras.filter(({ detectors }) => !detectors.length));
</script>

<section class="page-narrow">
	<PageHeader
		title="Detectors"
		description="A detector watches the cameras you choose, records what it sees and alerts the people you pick."
	>
		{#snippet actions()}
			{#if detectors.length}
				<Button href={resolve('detectors/add')}>
					<Plus data-icon="inline-start" aria-hidden="true" />Add detector
				</Button>
			{/if}
		{/snippet}
	</PageHeader>
	<MonitoringBanner />

	{#if detectors.length}
		<ul class="flex flex-col gap-3">
			{#each detectors as detector (detector.id)}
				{const { id, name, identity, preset, vlm, exporters } = $derived(detector)}
				{const people = $derived(alerted([detector], recipients))}
				{const presetName = $derived(presets.find((item) => item.id === preset?.id)?.name)}
				{const check = $derived(
					connections.find(({ id }) => vlm.some(({ connection }) => connection === id))
				)}
				<li>
					<a
						href={identity ? resolve('identities') : resolve(`detectors/add?id=${id}`)}
						aria-label={`Edit ${name}`}
						class="panel group flex items-center gap-4 px-5 py-4 transition-colors outline-none hover:bg-accent/60 focus-visible:ring-[3px] focus-visible:ring-ring/50"
					>
						<div class="flex min-w-0 flex-1 flex-col gap-2">
							<div class="flex flex-wrap items-center gap-x-2.5 gap-y-1">
								<CategoryDot seed={preset?.id ?? name} />
								<h2 class="text-base font-semibold">{name}</h2>
								{#if presetName && presetName !== name}
									<span class="text-sm text-muted-foreground">{presetName}</span>
								{/if}
							</div>
							<p class="text-sm text-muted-foreground">
								{cameraSummary(detector.cameras, cameras)}
							</p>
							<div class="flex flex-wrap gap-x-5 gap-y-1.5 text-sm">
								{#if identity}
									<span class="flex items-center gap-1.5">
										<ScanFace class="size-4 text-muted-foreground" aria-hidden="true" />
										Follows individuals for identities
									</span>
								{:else if people.length}
									<span class="flex items-center gap-1.5">
										<Bell class="size-4 text-muted-foreground" aria-hidden="true" />
										Alerts to {people.join(', ')}
									</span>
								{:else if !exporters.alarm}
									<span class="flex items-center gap-1.5">
										<BellOff class="size-4 text-muted-foreground" aria-hidden="true" />
										<span class="text-muted-foreground">No phone alerts</span>
									</span>
								{/if}
								{#if exporters.alarm}
									<span class="flex items-center gap-1.5">
										<BellRing class="size-4 text-muted-foreground" aria-hidden="true" />
										Rings the phone alarm
									</span>
								{/if}
								{#if check}
									<span class="flex items-center gap-1.5">
										<Sparkles class="size-4 text-muted-foreground" aria-hidden="true" />
										Checked by {check.name}
									</span>
								{/if}
							</div>
						</div>
						<ChevronRight
							class="size-5 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-0.5"
							aria-hidden="true"
						/>
					</a>
				</li>
			{/each}
		</ul>
		{#if unwatched.length}
			<p class="text-sm text-muted-foreground">
				{unwatched.length === 1
					? `${unwatched[0].name} is not watched by a detector, so it is for live viewing only.`
					: `${unwatched.map(({ name }) => name).join(', ')} are not watched by a detector, so they are for live viewing only.`}
			</p>
		{/if}
	{:else}
		<Empty.Root class="border border-dashed">
			<Empty.Header>
				<Empty.Media variant="icon"><ScanSearch aria-hidden="true" /></Empty.Media>
				<Empty.Title>No detectors yet</Empty.Title>
				<Empty.Description>
					{cameras.length
						? 'Your cameras show a live picture. Add a detector to record events and get alerts.'
						: 'Connect a camera first, then choose what to detect on it.'}
				</Empty.Description>
			</Empty.Header>
			<Empty.Content>
				{#if cameras.length}
					<Button href={resolve('detectors/add')}>Add a detector</Button>
				{:else}
					<Button href={resolve('streams/add')}>Add a camera</Button>
				{/if}
			</Empty.Content>
		</Empty.Root>
	{/if}
</section>
