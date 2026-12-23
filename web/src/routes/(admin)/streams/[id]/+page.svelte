<script lang="ts">
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import { ChevronRight } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import CameraSettings from '#lib/components/camera-settings.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import Pill from '#lib/components/pill.svelte';
	import { alerted } from '#lib/configuration.ts';
	import { getRecipients } from '#lib/remote/alerts.remote.ts';
	import { getCameras } from '#lib/remote/camera.remote.ts';

	const [cameras, recipients] = $derived(await Promise.all([getCameras(), getRecipients()]));
	const camera = $derived(cameras.find((item) => item.id === page.params.id));
	const back = { href: resolve('streams'), label: 'Cameras' };
</script>

<section class="page">
	{#if !camera}
		<PageHeader {back} title="Camera not found" description="It may have been removed." />
	{:else}
		<PageHeader {back} title={camera.name} />
		{#key camera.id}
			<CameraSettings initial={camera} onDone={async () => void (await goto(resolve('streams')))} />
		{/key}
		{const people = $derived(alerted(camera.detectors, recipients))}
		<section class="flex max-w-3xl flex-col gap-3" aria-labelledby="camera-detectors">
			<div class="flex flex-col gap-1">
				<h2 id="camera-detectors" class="text-base font-semibold">Detectors on this camera</h2>
				<p class="text-sm text-muted-foreground">
					{camera.detectors.length
						? 'A detector decides what is recorded and who is alerted.'
						: 'This camera is for live viewing only. Add it to a detector to record and alert.'}
				</p>
			</div>
			{#if camera.detectors.length}
				<ul class="panel divide-y">
					{#each camera.detectors as { id, name, preset } (id)}
						<li>
							<a
								href={resolve(`detectors/add?id=${id}`)}
								class="flex items-center gap-3 px-4 py-3 outline-none hover:bg-accent focus-visible:bg-accent"
							>
								<span class="flex min-w-0 flex-1">
									<Pill tone="category" seed={preset?.id ?? name}>{name}</Pill>
								</span>
								<ChevronRight class="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
							</a>
						</li>
					{/each}
				</ul>
			{/if}
			{#if people.length}
				<p class="text-sm text-muted-foreground">Alerts go to {people.join(', ')}.</p>
			{/if}
			<div>
				<Button href={resolve('detectors')} variant="outline" size="sm">
					{camera.detectors.length ? 'Manage detectors' : 'Choose a detector'}
				</Button>
			</div>
		</section>
	{/if}
</section>
