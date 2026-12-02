
-- ------
-- BGA framework: © Gregory Isabelli <gisabelli@boardgamearena.com> & Emmanuel Colin <ecolin@boardgamearena.com>
-- CastlesOfBurgundy implementation by fafa (with a little help from Nick Baker) - in public domain (all rights abandoned)
-- 
-- This code has been produced on the BGA studio platform for use on http://boardgamearena.com.
-- See http://en.boardgamearena.com/#!doc/Studio for more information.
-- -----

ALTER TABLE `gamelog` ADD `cob_canceled` TINYINT NOT NULL DEFAULT 0;

ALTER TABLE `player` ADD `turn_order` TINYINT UNSIGNED DEFAULT NULL;
-- turn_order is the turn order for this round (so not necessarily the same as ship_order in the
-- middle of a turn). It is set in stNewRound, from ship_order (to be confirmed).
ALTER TABLE `player` ADD `ship_order` TINYINT UNSIGNED DEFAULT NULL;
-- ship_order is the current order of the discs on the order track, so it's the turn order for
-- the NEXT round. It is updated each time a player places a ship.
ALTER TABLE `player` ADD `board_nb` varchar(16) DEFAULT NULL;
-- board numbers should NOT contain underscores!
ALTER TABLE `player` ADD `has_moved_this_turn` TINYINT UNSIGNED NOT NULL DEFAULT 0;
-- used for zombie pass
ALTER TABLE `player` ADD `gds_stor_0` TINYINT UNSIGNED DEFAULT NULL;
ALTER TABLE `player` ADD `gds_stor_1` TINYINT UNSIGNED DEFAULT NULL;
ALTER TABLE `player` ADD `gds_stor_2` TINYINT UNSIGNED DEFAULT NULL;
-- these 3 columns are used to store the goods type (1 to 6) of goods in player storage
ALTER TABLE `player` ADD `nb_workers` TINYINT UNSIGNED NOT NULL DEFAULT 0;
ALTER TABLE `player` ADD `nb_silverlings` TINYINT UNSIGNED NOT NULL DEFAULT 1;
ALTER TABLE `player` ADD `ship_position` TINYINT UNSIGNED NOT NULL DEFAULT 0;
ALTER TABLE `player` ADD `ship_level` TINYINT UNSIGNED NOT NULL DEFAULT 0;
ALTER TABLE `player` ADD `die_1` TINYINT UNSIGNED DEFAULT 0;
ALTER TABLE `player` ADD `die_2` TINYINT UNSIGNED DEFAULT 0;
ALTER TABLE `player` ADD `die_1_used` TINYINT UNSIGNED DEFAULT 0;
ALTER TABLE `player` ADD `die_2_used` TINYINT UNSIGNED DEFAULT 0;
ALTER TABLE `player` ADD `die_chosen` TINYINT UNSIGNED DEFAULT NULL;
-- die_chosen is not used anymore
ALTER TABLE `player` ADD `tile_in_storage_chosen` SMALLINT UNSIGNED DEFAULT NULL;
ALTER TABLE `player` ADD `tile_bought` TINYINT UNSIGNED NOT NULL DEFAULT 0;
-- 1 if this player has already used the "buy tile" action this turn
ALTER TABLE `player` ADD `dont_buy` TINYINT UNSIGNED NOT NULL DEFAULT 0;
ALTER TABLE `player` ADD `advantage` varchar(16) DEFAULT NULL;
-- can be castle, warehouse, carpenter, church, market, cityhall
ALTER TABLE `player` ADD `board_choice_1` TINYINT UNSIGNED DEFAULT NULL;
ALTER TABLE `player` ADD `board_choice_2` TINYINT UNSIGNED DEFAULT NULL;
ALTER TABLE `player` ADD `nb_dice_rolled` TINYINT UNSIGNED NOT NULL DEFAULT 0;
ALTER TABLE `player` ADD `nb_double_rolled` TINYINT UNSIGNED NOT NULL DEFAULT 0;
ALTER TABLE `player` ADD `hasKnowledge27` TINYINT UNSIGNED NOT NULL DEFAULT 0;
-- the two following lines are used for score table when reloading after the end of game
ALTER TABLE `player` ADD `score_ingame` SMALLINT UNSIGNED DEFAULT NULL;
ALTER TABLE `player` ADD `freespaces` TINYINT UNSIGNED DEFAULT NULL;

CREATE TABLE `player_backup` SELECT player_id, player_name, ship_order, board_nb, gds_stor_0, gds_stor_1,
            gds_stor_2, nb_workers, nb_silverlings, ship_position, ship_level, die_1, die_2, die_1_used,
            die_2_used, die_chosen, tile_in_storage_chosen, tile_bought, board_choice_1, board_choice_2,
            player_score, player_score_aux, hasKnowledge27, score_ingame, freespaces FROM `player`;
-- some of these columns are not needed for the purpose of backup, but it's convenient to add them
-- so that getAllDatas() doesn't need to retrieve datas from both player and player_backup tables

CREATE TABLE IF NOT EXISTS `bonus_tiles` (
  `id` TINYINT unsigned NOT NULL,
-- 0 to 11
  `type` varchar(16) NOT NULL,
-- can be 'animal', 'building', 'castle', 'knowledge', 'mine', 'ship'.
  `location` int(11) DEFAULT NULL,  
-- NULL or player_id
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8 ;
CREATE TABLE `bonus_tiles_backup` LIKE `bonus_tiles`;

CREATE TABLE IF NOT EXISTS `goods` (
  `id` SMALLINT unsigned NOT NULL,
  `type` TINYINT NOT NULL,
-- 1 to 6
  `location` varchar(16) NOT NULL DEFAULT 'draw',
-- can be draw, main_round, main_depot, storage, sold
  `location_arg` TINYINT UNSIGNED DEFAULT NULL,
-- can be depot number (1 to 6) on main board (location='main_depot'), round number (1 to 5) if location='main_round', or storage space (0 to 2) on player board
  `zone_nb` TINYINT UNSIGNED DEFAULT NULL,
-- used only for goods in main board depots, to display one stack (in one zone) for each goods type (color/number)
  `player_id` int(11) DEFAULT NULL,
-- BGA id of the player who has this goods tile in their storage or sold goods, or NULL if this tile is on the main board, or is not drawn yet
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8 ;
CREATE TABLE `goods_backup` LIKE `goods`;

CREATE TABLE IF NOT EXISTS `depot_zones` (
  `depot` TINYINT unsigned NOT NULL,
  `zone_nb` TINYINT NOT NULL,
  `goods_type` varchar(4) NOT NULL,
-- '1' to '6', but can also be 'sh1' to 'sh12' for shields expansion
  PRIMARY KEY (`depot`,`zone_nb`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8 ;
CREATE TABLE `depot_zones_backup` LIKE `depot_zones`;

CREATE TABLE IF NOT EXISTS `tiles` (
  `id` SMALLINT unsigned NOT NULL,
  `type` varchar(16) NOT NULL,
-- can be 'animal', 'building', 'castle', 'knowledge', 'mine', 'ship'.
  `subtype` varchar(16) NOT NULL,
-- name of the buildings and animal type, and also castle and ship to ease testing for tile's advantage
  `sprite_pos` TINYINT NOT NULL,
  `location` varchar(16) NOT NULL DEFAULT 'draw',
-- can be draw, mainboard, storage, estate, discard, discardPl (this one is for tiles discarded by players, that must be placed in discarded_tiles div when (re)loading game page, in case of an undo turn)
  `location_arg` varchar(16) DEFAULT NULL,
-- I chose varchar type for location_arg rather than int, because int would have forced to 
-- map 'castle', 'mine', etc., to numbers, which would have been less convenient for DB queries.
-- BUT this implies that we cannot sort queries on location_arg values (I think we won't need that)
-- if location is 'draw': location_arg can be 'castle', 'mine', etc., and 'black' for the central depot
-- if location is 'mainboard': location_arg is the id (from 0 to 31, depot 1 to 6 then central black depot) of the space where this tile is placed
-- if location is 'storage': location_arg is 0 to 2
-- if location is 'estate': location_arg is the id (from 0 to 36) of the space where this tile is placed
-- if location is 'discard': location_arg is the phase (number) when it was discarded
  `player_id` int(11) DEFAULT NULL,
-- BGA id of the player who has this tile in their storage or domain, or NULL if this tile is on the main board, is not drawn yet, or has been removed from the game (discarded) at the end of a phase (but not by a player to free their storage, because this can be undone)
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8 ;
CREATE TABLE `tiles_backup` LIKE `tiles`;

CREATE TABLE IF NOT EXISTS `moved_pieces` (
  `type` varchar(16) NOT NULL,
  `piece_id` SMALLINT unsigned NOT NULL,
  PRIMARY KEY (`type`,`piece_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8 ;

CREATE TABLE IF NOT EXISTS `temp_notifs` (
  `id` SMALLINT unsigned NOT NULL AUTO_INCREMENT,
  `notif_type` varchar(24) NOT NULL,
  `message` varchar(160) NOT NULL,
  `notif_args` BLOB NOT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8 AUTO_INCREMENT=1 ;
