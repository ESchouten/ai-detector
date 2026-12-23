<script lang="ts">
	import { resolve } from '$app/paths';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { untrack } from 'svelte';
	import { ArrowRight, Plus } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import CameraAdd from '#lib/components/camera-add.svelte';
	import CameraPicture from '#lib/components/camera-picture.svelte';
	import RestoreBackup from '#lib/components/restore-backup.svelte';
	import SetupDetection from '#lib/components/setup-detection.svelte';
	import SetupFinish from '#lib/components/setup-finish.svelte';
	import SetupSteps from '#lib/components/setup-steps.svelte';
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { getCameras } from '#lib/remote/camera.remote.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';
	import { setupStep } from '#lib/setup.ts';

	const [cameras, detectors] = $derived(await Promise.all([getCameras(), getDetectors()]));
	const step = $derived(
		setupStep(page.url.searchParams.get('step'), cameras.length, detectors.length)
	);
	// Without a camera its form opens directly; later visits show the saved ones.
	let addingCamera = $state(untrack(() => cameras.length === 0));
	const saving = new Attempt();

	const headings = {
		cameras: {
			title: 'Connect your cameras',
			description:
				'AI Detector looks for cameras on your network. Keep this computer on the same network as the cameras.'
		},
		detectors: {
			title: 'Choose what to detect',
			description:
				'Tick what each camera should watch for; everything else is set for you. A camera without a tick is for live viewing only.'
		},
		finish: {
			title: 'Start monitoring',
			description:
				'Choose who gets the alerts, then start. Monitoring keeps running in the background, also when this page is closed.'
		}
	};

	async function show(next: 'detectors' | 'finish') {
		await goto(resolve(`setup?step=${next}`));
	}
	// Navigate first: the form finishes updating before it is taken off the page.
	async function camerasAdded() {
		await show('detectors');
		addingCamera = false;
	}
</script>

<svelte:head><title>Set up · AI Detector</title></svelte:head>

<section class="mx-auto flex w-full max-w-3xl flex-col gap-8">
	<SetupSteps current={step} hasCameras={cameras.length > 0} disabled={saving.pending} />

	<header class="flex flex-col gap-2">
		<h1 class="text-2xl font-semibold tracking-tight text-balance sm:text-3xl">
			{headings[step].title}
		</h1>
		<p class="max-w-prose leading-relaxed text-pretty text-muted-foreground">
			{headings[step].description}
		</p>
	</header>

	{#if step === 'cameras'}
		{#if addingCamera}
			<CameraAdd
				onDone={camerasAdded}
				onCancel={cameras.length ? () => void (addingCamera = false) : undefined}
			/>
			{#if !cameras.length}
				<div class="flex flex-wrap items-center justify-between gap-3 border-t pt-6">
					<p class="text-sm text-muted-foreground">
						Setting up again? A backup of your settings brings everything back.
					</p>
					<RestoreBackup next={resolve('setup')} />
				</div>
			{/if}
		{:else}
			<ul class="grid gap-4 sm:grid-cols-2">
				{#each cameras as camera (camera.id)}
					<li>
						<CameraPicture
							id={camera.id}
							label={camera.name}
							monitored={camera.detectors.length > 0}
						/>
					</li>
				{/each}
			</ul>
			<div class="flex flex-wrap gap-3">
				<Button size="lg" href={resolve('setup?step=detectors')}>
					Continue<ArrowRight data-icon="inline-end" aria-hidden="true" />
				</Button>

				<Button size="lg" variant="outline" onclick={() => (addingCamera = true)}>
					<Plus data-icon="inline-start" aria-hidden="true" />Add more cameras
				</Button>
			</div>
		{/if}
	{:else if step === 'detectors'}
		<SetupDetection {saving} onDone={() => show('finish')} />
	{:else}
		<SetupFinish />
	{/if}
</section>
