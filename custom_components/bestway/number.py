"""Number platform support."""

from __future__ import annotations

from dataclasses import dataclass

from homeassistant.components.number import (
    NumberDeviceClass,
    NumberEntity,
    NumberEntityDescription,
    NumberMode,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory, UnitOfTemperature, UnitOfTime
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN, Icon
from .coordinator import BestwayUpdateCoordinator
from .entity import BestwayEntity, OptimisticValue
from .features import features_for
from .model import TEMPERATURE_LIMIT_BOUNDS, TemperatureLimit

_POOL_FILTER_TIME = NumberEntityDescription(
    key="pool_filter_time",
    name="Pool Filter Timer",
    icon=Icon.FILTER,
    native_unit_of_measurement=UnitOfTime.HOURS,
    native_max_value=24,
)


@dataclass(frozen=True, kw_only=True)
class TemperatureLimitDescription(NumberEntityDescription):
    """Describes a temperature limit number."""

    limit: TemperatureLimit


_TEMPERATURE_LIMITS = [
    TemperatureLimitDescription(
        key=key,
        name=name,
        icon=icon,
        limit=limit,
        device_class=NumberDeviceClass.TEMPERATURE,
        entity_category=EntityCategory.CONFIG,
        mode=NumberMode.BOX,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        native_min_value=TEMPERATURE_LIMIT_BOUNDS[limit][0],
        native_max_value=TEMPERATURE_LIMIT_BOUNDS[limit][1],
        native_step=1,
    )
    for key, name, icon, limit in (
        (
            "target_temperature_max",
            "Spa Maximum Target Temperature",
            Icon.TEMPERATURE_HIGH,
            TemperatureLimit.TARGET_MAX,
        ),
        (
            "target_temperature_min",
            "Spa Minimum Target Temperature",
            Icon.TEMPERATURE_LOW,
            TemperatureLimit.TARGET_MIN,
        ),
        (
            "display_temperature_max",
            "Spa Maximum Display Temperature",
            Icon.TEMPERATURE_HIGH,
            TemperatureLimit.DISPLAY_MAX,
        ),
        (
            "display_temperature_min",
            "Spa Minimum Display Temperature",
            Icon.TEMPERATURE_LOW,
            TemperatureLimit.DISPLAY_MIN,
        ),
    )
]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up number entities."""
    coordinator: BestwayUpdateCoordinator = hass.data[DOMAIN][config_entry.entry_id]
    entities: list[BestwayEntity] = []

    for device_id, device in coordinator.api.devices.items():
        features = features_for(device, config_entry.options)
        if features.pool_filter_timer:
            entities.append(
                PoolFilterTimeNumber(
                    coordinator, config_entry, device_id, _POOL_FILTER_TIME
                )
            )
        if features.temperature_limits:
            entities.extend(
                TemperatureLimitNumber(
                    coordinator, config_entry, device_id, description
                )
                for description in _TEMPERATURE_LIMITS
            )
    async_add_entities(entities)


class PoolFilterTimeNumber(BestwayEntity, NumberEntity):
    """Pool filter entity representing the number of hours to stay on for."""

    def __init__(
        self,
        coordinator: BestwayUpdateCoordinator,
        config_entry: ConfigEntry,
        device_id: str,
        description: NumberEntityDescription,
    ) -> None:
        """Initialize number."""
        super().__init__(coordinator, config_entry, device_id)
        self.entity_description = description
        self._attr_unique_id = f"{device_id}_{description.key}"

    @property
    def native_value(self) -> float | None:
        """Get the number of hours to stay on for."""
        if self.status is not None:
            return self.status.filter_timer_hours
        return None

    async def async_set_native_value(self, value: float) -> None:
        """Update the current value."""
        await self.coordinator.api.set_pool_timer(self.device_id, int(value))


class TemperatureLimitNumber(BestwayEntity, NumberEntity):
    """One bound of the range a spa displays, or accepts as a target."""

    entity_description: TemperatureLimitDescription

    def __init__(
        self,
        coordinator: BestwayUpdateCoordinator,
        config_entry: ConfigEntry,
        device_id: str,
        description: TemperatureLimitDescription,
    ) -> None:
        """Initialize number."""
        super().__init__(coordinator, config_entry, device_id)
        self.entity_description = description
        self._attr_unique_id = f"{device_id}_{description.key}"
        self._optimistic = OptimisticValue[int]()

    @property
    def _reported(self) -> int | None:
        if self.status is None:
            return None
        return self.status.temperature_limits.get(self.entity_description.limit)

    @property
    def native_value(self) -> float | None:
        """Get the limit."""
        if self._optimistic.value is not None:
            return self._optimistic.value
        return self._reported

    def _handle_coordinator_update(self) -> None:
        """Drop the optimistic value once confirmed or timed out."""
        self._optimistic.confirm(self._reported)
        super()._handle_coordinator_update()

    async def async_set_native_value(self, value: float) -> None:
        """Change the limit."""
        # The spa stores whole degrees Celsius; a Fahrenheit value rarely is one.
        celsius = round(value)
        try:
            await self.coordinator.api.set_temperature_limit(
                self.device_id, self.entity_description.limit, celsius
            )
        except ValueError as err:
            raise ServiceValidationError(
                f"Cannot set {self.entity_description.name}: {err}"
            ) from err
        self._optimistic.set(celsius)
        self.async_write_ha_state()
        await self.coordinator.async_request_refresh()
