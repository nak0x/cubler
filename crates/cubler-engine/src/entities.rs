//! Gameplay entities, stored in an ECS ([`hecs`]).
//!
//! Built-in components: [`Name`], [`Transform`], [`Body`] (link to a physics body),
//! [`Tags`] and [`Data`] (free-form JSON properties, so agents can prototype gameplay
//! state such as `{"hp": 10}` without writing Rust). Games add their own component types
//! directly on [`Entities::ecs`].

use cubler_core::{Error, Result, Transform, math::Vec3};
use cubler_physics::{BodyDesc, BodyHandle, PhysicsBackend};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Name(pub String);

/// Links an entity to a physics body; its [`Transform`] follows the body every tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Body(pub BodyHandle);

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tags(pub Vec<String>);

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Data(pub Map<String, Value>);

/// What to create. Everything but `position` is optional.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EntitySpec {
    pub name: Option<String>,
    pub position: Vec3,
    /// Attach a physics body (its `position` is overwritten by the entity's).
    pub body: Option<BodyDesc>,
    pub tags: Vec<String>,
    pub data: Map<String, Value>,
}

#[derive(Default)]
pub struct Entities {
    pub ecs: hecs::World,
}

impl std::fmt::Debug for Entities {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entities")
            .field("len", &self.ecs.len())
            .finish()
    }
}

fn parse_id(id: u64) -> Result<hecs::Entity> {
    hecs::Entity::from_bits(id).ok_or_else(|| Error::InvalidArgument(format!("bad entity id {id}")))
}

impl Entities {
    pub fn len(&self) -> u32 {
        self.ecs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ecs.is_empty()
    }

    pub fn spawn(&mut self, spec: EntitySpec, physics: &mut dyn PhysicsBackend) -> u64 {
        let mut builder = hecs::EntityBuilder::new();
        builder.add(Transform::from_translation(spec.position));
        if let Some(name) = spec.name {
            builder.add(Name(name));
        }
        if let Some(mut desc) = spec.body {
            desc.position = spec.position;
            builder.add(Body(physics.add_body(desc)));
        }
        builder.add(Tags(spec.tags));
        builder.add(Data(spec.data));
        self.ecs.spawn(builder.build()).to_bits().get()
    }

    pub fn despawn(&mut self, id: u64, physics: &mut dyn PhysicsBackend) -> Result<()> {
        let e = parse_id(id)?;
        if let Ok(body) = self.ecs.get::<&Body>(e) {
            physics.remove_body(body.0);
        }
        self.ecs
            .despawn(e)
            .map_err(|_| Error::NotFound(format!("entity {id}")))
    }

    /// Updates position (teleports the body too), merges `data` keys (null deletes a key)
    /// and replaces tags if given.
    pub fn update(
        &mut self,
        id: u64,
        position: Option<Vec3>,
        data: Option<Map<String, Value>>,
        tags: Option<Vec<String>>,
        physics: &mut dyn PhysicsBackend,
    ) -> Result<Value> {
        let e = parse_id(id)?;
        if !self.ecs.contains(e) {
            return Err(Error::NotFound(format!("entity {id}")));
        }
        if let Some(p) = position {
            if let Ok(mut t) = self.ecs.get::<&mut Transform>(e) {
                t.translation = p;
            }
            if let Some(h) = self.ecs.get::<&Body>(e).ok().map(|b| b.0) {
                physics.set_position(h, p)?;
            }
        }
        if let Some(patch) = data {
            let mut d = self.ecs.get::<&mut Data>(e).expect("spawned with Data");
            for (k, v) in patch {
                if v.is_null() {
                    d.0.remove(&k);
                } else {
                    d.0.insert(k, v);
                }
            }
        }
        if let Some(tags) = tags {
            self.ecs.get::<&mut Tags>(e).expect("spawned with Tags").0 = tags;
        }
        self.describe(id, physics)
    }

    pub fn describe(&self, id: u64, physics: &dyn PhysicsBackend) -> Result<Value> {
        let e = parse_id(id)?;
        let entity = self
            .ecs
            .entity(e)
            .map_err(|_| Error::NotFound(format!("entity {id}")))?;
        let body = entity.get::<&Body>().map(|b| b.0);
        Ok(json!({
            "id": id,
            "name": entity.get::<&Name>().map(|n| n.0.clone()),
            "position": entity.get::<&Transform>().map(|t| t.translation),
            "tags": entity.get::<&Tags>().map(|t| t.0.clone()).unwrap_or_default(),
            "data": entity.get::<&Data>().map(|d| d.0.clone()).unwrap_or_default(),
            "body": body,
            "body_state": body.and_then(|b| physics.body(b)),
        }))
    }

    /// All entities (optionally only those with `tag`), sorted by id.
    pub fn list(&self, tag: Option<&str>, physics: &dyn PhysicsBackend) -> Vec<Value> {
        let mut ids: Vec<u64> = self
            .ecs
            .iter()
            .filter(|e| match tag {
                None => true,
                Some(t) => e
                    .get::<&Tags>()
                    .is_some_and(|tags| tags.0.iter().any(|x| x == t)),
            })
            .map(|e| e.entity().to_bits().get())
            .collect();
        ids.sort_unstable();
        ids.into_iter()
            .filter_map(|id| self.describe(id, physics).ok())
            .collect()
    }

    /// Copies physics body positions into transforms. Runs once per tick.
    pub fn sync_from_physics(&mut self, physics: &dyn PhysicsBackend) {
        for (t, body) in self.ecs.query_mut::<(&mut Transform, &Body)>() {
            if let Some(s) = physics.body(body.0) {
                t.translation = s.position;
            }
        }
    }
}
