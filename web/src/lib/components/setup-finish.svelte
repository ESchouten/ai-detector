<script lang="ts">
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { Bell, BellRing, Cctv, LoaderCircle, Play } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import IdentityProvider from '#lib/components/identity-provider.svelte';
	import NotificationEditor from '#lib/components/notification-editor.svelte';
	import PhoneAlarmEditor from '#lib/components/phone-alarm-editor.svelte';
	import { alerted } from '#lib/configuration.ts';
	import { useRuntimeStatus } from '#lib/hooks/runtime-status.svelte.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import { getAlarm, getRecipients } from '#lib/remote/alerts.remote.ts';
	import { getCameras } from '#lib/remote/camera.remote.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';
	import { getIndividualKinds, getSeenAcross } from '#lib/remote/identities.remote.ts';
	import { startDetector, stopDetector } from '#lib/remote/runtime.remote.ts';

	// The last step: who gets the alerts, and start. It makes way once the cameras are watched.
	const monitor = useRuntimeStatus();
	const runtime = $derived(monitor.runtime);
	const [cameras, detectors, recipients, alarm] = $derived(
		await Promise.all([getCameras(), getDetectors(), getRecipients(), getAlarm()])
	);
	/** Those that a machine on the farm can name, such as a milking robot. */
	const named = $derived(
		(await getIndividualKinds()).find(({ followed, places }) => followed && places)
	);
	const people = $derived(alerted(detectors, recipients));
	const rings = $derived(detectors.some(({ exporters }) => exporters.alarm));
	/** What is being connected for the alerts. */
	let connecting = $state<'telegram' | 'alarm'>();
	let starting = $state(false);
	let message = $state('');
	// A detector that keeps stopping is still being started: say so, and leave if it comes up.
	const problem = $derived(message || (starting ? runtime.failing : undefined));

	$effect(() => {
		if (!starting) return;

		if (runtime.readiness === 'monitoring' || runtime.readiness === 'degraded')
			void goto(resolve('streams'));
		else if (runtime.phase === 'failed') {
			starting = false;
			message = runtime.message;
		}
	});

	async function run(action: typeof startDetector | typeof stopDetector, failed: string) {
		message = '';
		try {
			await action();
			await refresh(monitor.query);
			starting = action === startDetector;
		} catch (cause) {
			message = errorMessage(cause, failed);
		}
	}
</script>

<div class="flex flex-col gap-6">
	{#if monitor.stale}
		<Alert.Root variant="destructive">
			<Alert.Title>Status unavailable</Alert.Title>
			<Alert.Description>Connection to the app was lost. Reconnecting…</Alert.Description>
		</Alert.Root>
	{/if}

	<ul class="panel divide-y">
		{#each cameras as { id, name, detectors } (id)}
			<li class="flex items-center gap-3 px-4 py-3.5">
				<Cctv class="size-5 shrink-0 text-muted-foreground" aria-hidden="true" />
				<div class="flex min-w-0 flex-1 flex-col gap-0.5">
					<p class="text-sm font-medium break-words">{name}</p>
					<p class="text-sm break-words text-muted-foreground">
						{detectors.length ? detectors.map(({ name }) => name).join(', ') : 'Live view only'}
					</p>
				</div>
			</li>
		{/each}
	</ul>

	{#if named}
		<IdentityProvider cameras={(await getSeenAcross(named.id)).cameras} searching />
	{/if}

	{#if detectors.some(({ identity }) => !identity)}
		<section class="flex flex-col gap-3" aria-labelledby="setup-alerts">
			<h2 id="setup-alerts" class="text-base font-semibold">Alerts</h2>
			<ul class="panel divide-y">
				<li class="flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-3.5">
					<Bell class="size-5 shrink-0 text-muted-foreground" aria-hidden="true" />
					<div class="flex min-w-0 flex-1 basis-48 flex-col">
						<p class="text-sm font-medium">Messages</p>
						<p class="text-sm text-muted-foreground">
							{people.length
								? `Alerts go to ${people.join(', ')}.`
								: 'A Telegram message with the footage of each event.'}
						</p>
					</div>
					<Button
						variant="outline"
						size="sm"
						disabled={starting}
						onclick={() => (connecting = 'telegram')}
					>
						{people.length ? 'Connect another phone or group' : 'Connect Telegram'}
					</Button>
				</li>
				<li class="flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-3.5">
					<BellRing class="size-5 shrink-0 text-muted-foreground" aria-hidden="true" />
					<div class="flex min-w-0 flex-1 basis-48 flex-col">
						<p class="text-sm font-medium">Alarm</p>
						<p class="text-sm text-muted-foreground">
							{rings
								? 'Rings the phone alarm'
								: 'A loud alarm through the ntfy app, also at night.'}
						</p>
					</div>
					{#if !alarm.saved}
						<Button
							variant="outline"
							size="sm"
							disabled={starting}
							onclick={() => (connecting = 'alarm')}
						>
							Connect ntfy
						</Button>
					{/if}
				</li>
			</ul>
			{#if !people.length && !rings}
				<p class="text-sm text-muted-foreground">
					Without alerts, recordings still appear in this app.
				</p>
			{/if}
		</section>
	{/if}

	{#if starting && !problem}
		<p role="status" class="flex items-center gap-2 text-sm text-muted-foreground">
			<LoaderCircle class="size-4 shrink-0 animate-spin" aria-hidden="true" />
			{runtime.preparation ?? runtime.message}
		</p>
	{/if}
	{#if problem}
		<Alert.Root variant="destructive">
			<Alert.Title>Setup needs attention</Alert.Title>
			<Alert.Description>{problem}</Alert.Description>
		</Alert.Root>
	{/if}

	<div class="flex flex-wrap gap-3">
		{#if !detectors.length}
			<Button size="lg" href={resolve('streams')}>Open cameras</Button>
		{:else if runtime.phase === 'running' && !starting}
			<Button size="lg" href={resolve('detections')}>Open recordings</Button>
		{:else}
			<Button
				size="lg"
				disabled={starting || monitor.stale}
				onclick={() => run(startDetector, 'Could not start monitoring. Try again.')}
			>
				{#if starting}<LoaderCircle
						data-icon="inline-start"
						class="animate-spin"
						aria-hidden="true"
					/>{:else}<Play data-icon="inline-start" aria-hidden="true" />{/if}
				{starting ? 'Starting monitoring…' : 'Start monitoring'}
			</Button>
			{#if starting}
				<Button
					size="lg"
					variant="outline"
					onclick={() => run(stopDetector, 'Could not pause monitoring. Try again.')}
				>
					Cancel
				</Button>
			{/if}
		{/if}
	</div>
</div>

<Dialog.Root
	bind:open={
		() => !!connecting,
		(open) => {
			if (!open) connecting = undefined;
		}
	}
>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-xl">
		<Dialog.Header>
			<Dialog.Title>{connecting === 'alarm' ? 'Connect ntfy' : 'Connect Telegram'}</Dialog.Title>
		</Dialog.Header>
		{#if connecting === 'alarm'}
			<PhoneAlarmEditor
				onSaved={() => (connecting = undefined)}
				onCancel={() => (connecting = undefined)}
			/>
		{:else if connecting}
			<NotificationEditor
				onSaved={() => (connecting = undefined)}
				onCancel={() => (connecting = undefined)}
			/>
		{/if}
	</Dialog.Content>
</Dialog.Root>
