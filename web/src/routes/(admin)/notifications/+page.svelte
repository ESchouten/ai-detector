<script lang="ts">
	import { resolve } from '$app/paths';
	import { Bell, BellRing, Plus } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Empty from '#lib/components/ui/empty/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import { Switch } from '#lib/components/ui/switch/index.ts';
	import LinkRows from '#lib/components/link-rows.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import { getAlarm, getRecipients, saveAlarmOutages } from '#lib/remote/alerts.remote.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';
	import { alertsTo } from '#lib/configuration.ts';
	const [detectors, recipients, alarm] = $derived(
		await Promise.all([getDetectors(), getRecipients(), getAlarm()])
	);
	const names = (detectors: { name: string }[]) => detectors.map(({ name }) => name).join(', ');
	const ringing = $derived(names(detectors.filter(({ exporters }) => exporters.alarm)));
	let savingAlarmOutages = $state<boolean | null>(null);
	let notificationError = $state('');

	async function setAlarmOutages(enabled: boolean) {
		savingAlarmOutages = enabled;
		notificationError = '';
		try {
			await saveAlarmOutages(enabled);
			await refresh(getAlarm());
		} catch (cause) {
			notificationError = errorMessage(
				cause,
				'Camera notifications could not be saved. Try again.'
			);
		} finally {
			savingAlarmOutages = null;
		}
	}
</script>

<section class="page-narrow">
	<PageHeader
		back={{ href: resolve('settings'), label: 'Settings' }}
		title="Alerts"
		description="Choose how you hear about what a detector sees: a message with the footage, a loud alarm on your phone, or both."
	/>
	<div class="flex flex-wrap items-center justify-between gap-3">
		<div class="flex flex-col gap-1">
			<h2 id="alerts-messages" class="text-base font-semibold">Messages</h2>
			<p class="text-sm text-muted-foreground">
				Through Telegram, the footage goes to these people. They can confirm it or mark it as a
				false alarm right there.
			</p>
		</div>
		{#if recipients.length}
			<Button href={resolve('notifications/add')}>
				<Plus data-icon="inline-start" aria-hidden="true" />Add recipient
			</Button>
		{/if}
	</div>
	{#if recipients.length}
		<LinkRows
			items={recipients.map(({ id, name }) => {
				const alerting = names(detectors.filter((detector) => alertsTo(detector, id)));
				return {
					title: name,
					href: resolve(`notifications/add?id=${id}`),
					icon: Bell,
					description: alerting ? `Alerts from ${alerting}` : 'Not used by a detector yet'
				};
			})}
		/>
	{:else}
		<Empty.Root class="border border-dashed">
			<Empty.Header>
				<Empty.Media variant="icon"><Bell aria-hidden="true" /></Empty.Media>
				<Empty.Title>No Telegram recipients yet</Empty.Title>
				<Empty.Description>
					Connect Telegram to get each event on your phone. Monitoring and recording also work
					without alerts.
				</Empty.Description>
			</Empty.Header>
			<Empty.Content>
				<Button href={resolve('notifications/add')}>Connect your phone</Button>
			</Empty.Content>
		</Empty.Root>
	{/if}
	<div class="flex flex-col gap-1">
		<h2 id="alerts-alarm" class="text-base font-semibold">Alarm</h2>
		<p class="text-sm text-muted-foreground">
			Through the free ntfy app, your phone rings loudly, also at night, with a picture of what the
			detector saw.
		</p>
	</div>
	{#if alarm.saved}
		<LinkRows
			items={[
				{
					title: 'Phone alarm',
					href: resolve('notifications/alarm'),
					icon: BellRing,
					description: ringing ? `Rings for ${ringing}` : 'Not used by a detector yet'
				}
			]}
		/>
	{:else}
		<Empty.Root class="border border-dashed">
			<Empty.Header>
				<Empty.Media variant="icon"><BellRing aria-hidden="true" /></Empty.Media>
				<Empty.Title>No phone alarm yet</Empty.Title>
				<Empty.Description>
					Connect ntfy to wake up for a detection with a loud alarm.
				</Empty.Description>
			</Empty.Header>
			<Empty.Content>
				<Button href={resolve('notifications/alarm')}>Connect ntfy</Button>
			</Empty.Content>
		</Empty.Root>
	{/if}
	{#if alarm.saved}
		<Field.Group class="panel gap-4 p-4">
			<Field.Field orientation="horizontal" data-disabled={savingAlarmOutages !== null}>
				<Field.Content>
					<Field.Label for="camera-offline-alarm">Camera offline</Field.Label>
					<Field.Description id="camera-offline-alarm-help">
						After five minutes without monitoring, and when monitoring resumes. A normal
						notification in ntfy, without the alarm sound.
					</Field.Description>
				</Field.Content>
				<Switch
					id="camera-offline-alarm"
					checked={savingAlarmOutages ?? alarm.outages}
					onCheckedChange={setAlarmOutages}
					disabled={savingAlarmOutages !== null}
					aria-describedby="camera-offline-alarm-help"
				/>
			</Field.Field>
			{#if notificationError}
				<p role="alert" class="text-sm text-danger-foreground">{notificationError}</p>
			{/if}
		</Field.Group>
	{/if}
</section>
