<?php

/**
 *------
 * BGA framework: © Gregory Isabelli <gisabelli@boardgamearena.com> & Emmanuel Colin <ecolin@boardgamearena.com>
 * CastlesOfBurgundy implementation by fafa (with a little help from Nick Baker) - in public domain (all rights abandoned)
 *
 * This code has been produced on the BGA studio platform for use on http://boardgamearena.com.
 * See http://en.boardgamearena.com/#!doc/Studio for more information.
 * -----
 *
 * stats.inc.php
 *
 * CastlesOfBurgundy game statistics description
 *
 */

/*
    In this file, you are describing game statistics, that will be displayed at the end of the
    game.
    
    !! After modifying this file, you must use "Reload  statistics configuration" in BGA Studio backoffice
    ("Control Panel" / "Manage Game" / "Your Game")
    
    There are 2 types of statistics:
    _ table statistics, that are not associated to a specific player (ie: 1 value for each game).
    _ player statistics, that are associated to each players (ie: 1 value for each player in the game).

    Statistics types can be "int" for integer, "float" for floating point values, and "bool" for boolean
    
    Once you defined your statistics there, you can start using "initStat", "setStat" and "incStat" method
    in your game logic, using statistics names defined below.
    
    !! It is not a good idea to modify this file when a game is running !!

    If your game is already public on BGA, please read the following before any change:
    http://en.doc.boardgamearena.com/Post-release_phase#Changes_that_breaks_the_games_in_progress
    
    Notes:
    * Statistic index is the reference used in setStat/incStat/initStat PHP method
    * Statistic index must contains alphanumerical characters and no space. Example: 'turn_played'
    * Statistics IDs must be >=10
    * Two table statistics can't share the same ID, two player statistics can't share the same ID
    * A table statistic can have the same ID than a player statistics
    * Statistics ID is the reference used by BGA website. If you change the ID, you lost all historical statistic data. Do NOT re-use an ID of a deleted statistic
    * Statistic name is the English description of the statistic as shown to players
    
*/

$stats_type = array(

    // Statistics global to table
    "table" => array(


/*
        Examples:


        "table_teststat1" => array(   "id"=> 10,
                                "name" => totranslate("table test stat 1"), 
                                "type" => "int" ),
                                
        "table_teststat2" => array(   "id"=> 11,
                                "name" => totranslate("table test stat 2"), 
                                "type" => "float" )
*/  
    ),
    
    // Statistics existing for each player
    "player" => array(
    
        "workers_action" => array("id"=> 10,
                    "name" => totranslate("Number of take workers actions (including free actions)"),
                    "type" => "int" ),

        "sellGoods_action" => array("id"=> 11,
                    "name" => totranslate("Number of sell goods actions (including free actions)"),
                    "type" => "int" ),

        "takeTile_action" => array("id"=> 12,
                    "name" => totranslate("Number of take tile actions (including free actions, but not bought tiles)"),
                    "type" => "int" ),

        "placeTile_action" => array("id"=> 13,
                    "name" => totranslate("Number of place tile actions (including free actions)"),
                    "type" => "int" ),

        "boughtTiles" => array("id"=> 14,
                    "name" => totranslate("Number of tiles bought"),
                    "type" => "int" ),

        "free_action" => array("id"=> 15,
                    "name" => totranslate("Number of free actions (advantage)"),
                    "type" => "int" ),

        "points_soldGoods" => array("id"=> 16,
                    "name" => totranslate("Points with sold goods"),
                    "type" => "int" ),

        "points_regions" => array("id"=> 17,
                    "name" => totranslate("Points with regions"),
                    "type" => "int" ),

        "points_animals" => array("id"=> 18,
                    "name" => totranslate("Points with animals"),
                    "type" => "int" ),

        "points_watchtowers" => array("id"=> 19,
                    "name" => totranslate("Points with watchtowers"),
                    "type" => "int" ),

        "points_bonusTiles" => array("id"=> 20,
                    "name" => totranslate("Points with bonus tiles"),
                    "type" => "int" ),

        "points_knowledgeTiles" => array("id"=> 21,
                    "name" => totranslate("Points with yellow tiles (end of game)"),
                    "type" => "int" ),

        "points_unsGoods" => array("id"=> 22,
                    "name" => totranslate("Points with unsold goods (end of game)"),
                    "type" => "int" ),

        "points_silverlings" => array("id"=> 23,
                    "name" => totranslate("Points with silver coins (end of game)"),
                    "type" => "int" ),

        "points_workers" => array("id"=> 24,
                    "name" => totranslate("Points with workers (end of game)"),
                    "type" => "int" ),

        "points_total" => array("id"=> 25,
                    "name" => totranslate("Total points"),
                    "type" => "int" ),

        "double_percentage" => array("id"=> 26,
                    "name" => totranslate("Percentage of double rolled"),
                    "type" => "float" ),

/*
        Examples:    
        
        
        "player_teststat1" => array(   "id"=> 10,
                                "name" => totranslate("player test stat 1"), 
                                "type" => "int" ),
                                
        "player_teststat2" => array(   "id"=> 11,
                                "name" => totranslate("player test stat 2"), 
                                "type" => "float" )

*/    
    )

);
